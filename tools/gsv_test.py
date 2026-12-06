# Benchmark GPT-SoVITS zero-shot cloning of assets/voice/ref.wav on CPU (PyTorch).
# usage (from third_party/GPT-SoVITS): ../gsv-venv/bin/python ../../tools/gsv_test.py <version v2|v2Pro> <out_dir>
import sys, os, time, numpy as np, soundfile as sf
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "GPT_SoVITS")]
import torch
torch.set_num_threads(int(os.environ.get("NT", "8")))
from TTS_infer_pack.TTS import TTS, TTS_Config

ver, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
root = "../.."
cfg = TTS_Config("GPT_SoVITS/configs/tts_infer.yaml")
cfg_ = TTS_Config({"custom": {**cfg.default_configs[ver], "device": "cpu", "is_half": False, "version": ver}})
t = time.time(); tts = TTS(cfg_); print(f"load {time.time() - t:.1f}s", flush=True)
TEXTS = ["你好呀，我是銀月，你的数字助手。今天想聊点什么？",
         "最近的咖啡店就在商场一楼，出门右转走大概五十米就到了。",
         "没问题，我帮你查一下，请稍等片刻。"]
for i, text in enumerate(TEXTS * 2):
    t0 = time.time()
    sr, wav = next(tts.run({"text": text, "text_lang": "zh", "ref_audio_path": f"{root}/assets/voice/ref.wav",
                            "prompt_text": open(f"{root}/assets/voice/ref.txt").read().strip(), "prompt_lang": "zh",
                            "top_k": 15, "top_p": 1, "temperature": 1, "text_split_method": "cut0",
                            "batch_size": 1, "parallel_infer": False, "seed": i}))
    dt = time.time() - t0
    sf.write(f"{out}/gsv{i}.wav", wav, sr)
    print(f"{i}: {len(wav) / sr:.1f}s audio in {dt:.2f}s = x{len(wav) / sr / dt:.1f} real time", flush=True)
