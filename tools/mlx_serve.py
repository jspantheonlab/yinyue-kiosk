#!/usr/bin/env python3
"""Unified Apple Silicon MLX GPU server for Yinyue (LLM + Qwen3-TTS voice cloning + optional Qwen3-ASR).

Exposes:
  GET  /health               -> {"status": "ok", "service": "yinyue-mlx", ...}
  POST /v1/chat/completions  -> OpenAI-compatible SSE streaming chat (with system-prompt KV prefix cache)
  POST /tts                  -> GPT-SoVITS-compatible JSON -> 24 kHz PCM16 WAV (Qwen3-TTS Base voice clone)
  POST /asr                  -> Raw WAV bytes -> {"text": "..."} (optional, when MLX_ASR_MODEL is set)
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import threading
import time
import wave
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler
import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

app = FastAPI(title="yinyue-mlx")
gpu_lock = threading.Lock()

# Loaded models & caches
llm_model = None
llm_tok = None
llm_name = ""
# Cached KV state for the most recent system prompt prefix (avoids re-prefilling fanren.md every turn)
prefix_tokens: list[int] = []
prefix_cache_state = None

tts_model = None
tts_name = ""
ref_audio_cache: dict[str, tuple[mx.array, int]] = {}

asr_model = None
asr_name = ""


def resolve_model(env_key: str, local_rel: str, hf_default: str) -> str:
    val = os.environ.get(env_key, "").strip()
    if val:
        return val
    if Path(local_rel).is_dir():
        return str(Path(local_rel).resolve())
    return hf_default


def pcm_to_wav_bytes(samples: np.ndarray, sr: int) -> bytes:
    pcm16 = np.clip(samples, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def load_ref_audio(path: str, target_sr: int = 24000) -> mx.array:
    cached = ref_audio_cache.get(path)
    if cached is not None and cached[1] == target_sr:
        return cached[0]
    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr and len(data) > 0:
        ratio = sr / target_sr
        idx = np.arange(int(len(data) / ratio)) * ratio
        lo = np.floor(idx).astype(np.int64)
        hi = np.minimum(lo + 1, len(data) - 1)
        frac = (idx - lo).astype(np.float32)
        data = data[lo] * (1.0 - frac) + data[hi] * frac
    arr = mx.array(data.astype(np.float32))
    ref_audio_cache[path] = (arr, target_sr)
    return arr


def load_models(llm_id: str, tts_id: str, asr_id: str) -> None:
    global llm_model, llm_tok, llm_name, tts_model, tts_name, asr_model, asr_name
    t0 = time.perf_counter()
    if llm_id and llm_id.lower() != "none":
        ts = time.perf_counter()
        llm_model, llm_tok = mlx_lm.load(llm_id)
        llm_name = llm_id
        print(f"[mlx] LLM loaded ({llm_id}) in {time.perf_counter() - ts:.2f}s", flush=True)
    if tts_id and tts_id.lower() != "none":
        from mlx_audio.tts.utils import load_model as load_tts

        ts = time.perf_counter()
        tts_model = load_tts(tts_id)
        tts_name = tts_id
        print(f"[mlx] TTS loaded ({tts_id}) in {time.perf_counter() - ts:.2f}s", flush=True)
    if asr_id and asr_id.lower() != "none":
        from mlx_audio.stt.utils import load_model as load_stt

        ts = time.perf_counter()
        asr_model = load_stt(asr_id)
        asr_name = asr_id
        print(f"[mlx] ASR loaded ({asr_id}) in {time.perf_counter() - ts:.2f}s", flush=True)
    print(f"[mlx] all models ready in {time.perf_counter() - t0:.2f}s (active GPU mem: {mx.get_active_memory()/1e9:.2f} GB)", flush=True)


def clone_kv_cache(cache):
    """Deep-copy a KVCache list by cloning underlying MLX arrays (cheap copy-on-write on unified memory)."""
    out = make_prompt_cache(llm_model)
    for dst, src in zip(out, cache):
        dst.offset = src.offset
        if getattr(src, "keys", None) is not None:
            dst.keys = mx.array(src.keys)
        if getattr(src, "values", None) is not None:
            dst.values = mx.array(src.values)
    return out


def get_system_prefix_cache(messages: list[dict], enable_thinking: bool):
    """Compute or reuse KV cache for the system prompt prefix (first message when role == system)."""
    global prefix_tokens, prefix_cache_state
    if not messages or messages[0].get("role") != "system":
        return None, None
    sys_only = [messages[0]]
    try:
        sys_text = llm_tok.apply_chat_template(sys_only, tokenize=False, add_generation_prompt=False, enable_thinking=enable_thinking)
    except TypeError:
        sys_text = llm_tok.apply_chat_template(sys_only, tokenize=False, add_generation_prompt=False)
    sys_ids = llm_tok.encode(sys_text, add_special_tokens=False)
    if len(sys_ids) < 32:
        return None, None
    if prefix_cache_state is not None and sys_ids == prefix_tokens:
        return sys_ids, clone_kv_cache(prefix_cache_state)
    # Build fresh prefix KV cache once for this system prompt
    cache = make_prompt_cache(llm_model)
    # Prefill all tokens of system prefix except last (or full prefix) via model forward
    x = mx.array(sys_ids)[None]
    llm_model(x, cache=cache)
    mx.eval([c.state for c in cache])
    prefix_tokens = sys_ids
    prefix_cache_state = cache
    return sys_ids, clone_kv_cache(cache)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "yinyue-mlx",
        "llm": llm_name or None,
        "tts": tts_name or None,
        "asr": asr_name or None,
        "gpu_gb": round(mx.get_active_memory() / 1e9, 2),
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    if llm_model is None:
        raise HTTPException(status_code=503, detail="LLM not loaded")
    body = await request.json()
    messages = body.get("messages", [])
    max_tokens = int(body.get("max_tokens", 256))
    stream = bool(body.get("stream", True))
    temp = float(body.get("temperature", 0.3))
    top_p = float(body.get("top_p", 0.9))
    ct_kwargs = body.get("chat_template_kwargs") or {}
    enable_thinking = bool(ct_kwargs.get("enable_thinking", False))

    try:
        full_prompt = llm_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        full_prompt = llm_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_ids = llm_tok.encode(full_prompt, add_special_tokens=False)
    sampler = make_sampler(temp=temp, top_p=top_p)

    def gen_tokens():
        with gpu_lock:
            sys_ids, kv = get_system_prefix_cache(messages, enable_thinking)
            if sys_ids is not None and len(full_ids) > len(sys_ids) and full_ids[: len(sys_ids)] == sys_ids:
                prompt_arg = full_ids[len(sys_ids) :]
                prompt_cache = kv
            else:
                prompt_arg = full_ids
                prompt_cache = None
            try:
                for resp in mlx_lm.stream_generate(
                    llm_model,
                    llm_tok,
                    prompt=prompt_arg,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    prompt_cache=prompt_cache,
                ):
                    if resp.text:
                        yield resp.text
            finally:
                mx.clear_cache()

    if not stream:
        text = await asyncio.to_thread(lambda: "".join(gen_tokens()))
        return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}

    def sse():
        for piece in gen_tokens():
            payload = json.dumps({"choices": [{"delta": {"content": piece}}]}, ensure_ascii=False)
            yield f"data: {payload}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


@app.post("/tts")
async def tts_endpoint(request: Request):
    if tts_model is None:
        raise HTTPException(status_code=503, detail="TTS not loaded")
    body = await request.json()
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="empty text")
    ref_path = body.get("ref_audio_path") or ""
    ref_text = (body.get("prompt_text") or "").strip() or None
    lang_raw = (body.get("text_lang") or "zh").lower()
    lang_code = "chinese" if lang_raw in ("zh", "chinese") else ("english" if lang_raw in ("en", "english") else "auto")

    def run_tts() -> bytes:
        with gpu_lock:
            ref_arr = load_ref_audio(ref_path, getattr(tts_model, "sample_rate", 24000)) if ref_path and Path(ref_path).is_file() else None
            # Cap codec tokens (~5 per char + 32 base) to prevent runaway silence tails
            max_tokens = min(600, 32 + 5 * len(text))

            def synth_once():
                chunks = []
                sr = getattr(tts_model, "sample_rate", 24000)
                for res in tts_model.generate(
                    text=text,
                    ref_audio=ref_arr,
                    ref_text=ref_text,
                    lang_code=lang_code,
                    max_tokens=max_tokens,
                ):
                    sr = res.sample_rate
                    chunks.append(np.array(res.audio, dtype=np.float32))
                if not chunks:
                    return np.zeros(int(sr * 0.1), dtype=np.float32), sr
                return np.concatenate(chunks), sr

            try:
                audio, sr = synth_once()
                # Guard against occasional silent generation: retry once
                if len(audio) == 0 or float(np.max(np.abs(audio))) < 0.02:
                    audio, sr = synth_once()
            finally:
                mx.clear_cache()
            return pcm_to_wav_bytes(audio, sr)

    wav_bytes = await asyncio.to_thread(run_tts)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/asr")
async def asr_endpoint(request: Request):
    if asr_model is None:
        raise HTTPException(status_code=503, detail="ASR not loaded")
    raw = await request.body()
    if not raw:
        return {"text": ""}

    def run_asr() -> str:
        data, _sr = sf.read(io.BytesIO(raw), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        with gpu_lock:
            try:
                res = asr_model.generate(mx.array(data))
                return getattr(res, "text", str(res)).strip()
            finally:
                mx.clear_cache()

    text = await asyncio.to_thread(run_asr)
    return {"text": text}


def main():
    p = argparse.ArgumentParser(description="Yinyue Apple Silicon MLX GPU server")
    p.add_argument("-a", "--host", default="127.0.0.1")
    p.add_argument("-p", "--port", type=int, default=9890)
    p.add_argument("--llm", default=resolve_model("MLX_LLM_MODEL", "models/mlx/Qwen3-1.7B-4bit", "mlx-community/Qwen3-1.7B-4bit"))
    p.add_argument("--tts", default=resolve_model("MLX_TTS_MODEL", "models/mlx/Qwen3-TTS-12Hz-0.6B-Base-8bit", "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"))
    p.add_argument("--asr", default=os.environ.get("MLX_ASR_MODEL", "").strip())
    args = p.parse_args()
    load_models(args.llm, args.tts, args.asr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
