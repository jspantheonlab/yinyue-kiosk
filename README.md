# Digital human kiosk (Rust + OpenVINO)

Streaming Wav2Lip lip-sync on a half-body idle loop, sent to a browser or kiosk as one WebRTC stream (H.264 + Opus).

## Status
- [x] Wav2Lip GAN → OpenVINO IR (`tools/convert_wav2lip.py`), matches PyTorch to 7e-4
- [x] Streaming mel port in Rust (`src/mel.rs`), matches Wav2Lip to 2e-5 (interior columns)
- [x] Lip-sync engine (`src/lipsync.rs`): batched inference plus a feathered lower-face blend; still image or looping clip avatar
- [x] Half-body boomerang avatar (`tools/prep_video.py`): clip → 25 fps forward+reverse loop with a smoothed face box per frame. Sample: Mixkit clip 4870 (Mixkit free licence), 720×960, 12 s, kept JPEG-encoded in RAM (17 MB)
- [x] Previous default `assets/fox5.json`: same with a 3° sway (`--sway 3`, head travels ~165 px across the loop)
- [x] Default avatar `assets/fox7.json`: boomerang from 1.2 s of a second screen recording (`assets/gen/yinyue_clip.mov`) with the falling snow painted out (`--desnow`: small bright specks that move on their own, checked against motion-aligned frames 0.2 s away, so eye catchlights and jewellery stay): `prep_video.py assets/gen/yinyue_clip.mov assets/fox7 --crop 1083:1454:1004:201 --start 0 --secs 1.2 --height 2048 --upscale --matte --closed-mouth --desnow` (1524×2048, 58 frames, ~5 min)
- [x] Previous avatar `assets/fox6.json` (`AVATAR=assets/fox6.json ./run.sh`): boomerang from 1.1 s of a screen-recorded clip (`assets/gen/linglong_clip.mov`), cropped above the burned-in subtitles: `prep_video.py assets/gen/linglong_clip.mov assets/fox6 --crop 1083:1454:1004:201 --start 0 --secs 1.1 --height 2048 --upscale --matte --closed-mouth` (1524×2048, 54 frames)
- [x] `assets/fox4.json`: `assets/fox3` plus a slow 1.5° body sway and slight breathing (`--sway 1.5`, head moves ~40 px each way at 2K, seamless over the 7.4 s loop)
- [x] `assets/fox3.json` (2K, generated, very still): the closed-mouth frame at 10.0 s of your screen recording, cut out onto a plain background (`assets/gen/still.jpg`), animated by LTX-Video 2B on OpenVINO GenAI `Image2VideoPipeline` (`tools/gen_idle.py models/LTX-Video-int8-ov assets/gen/still.jpg assets/gen/idle.mp4`: 97 frames 768x1024, 30 steps, 46 min on CPU; weights `rahmanbazarov/LTX-Video-int8-ov`), then `tools/prep_video.py assets/gen/idle.mp4 assets/fox3 --start 0.16 --secs 4 --height 2048 --upscale --matte` (Real-ESRGAN x4 to 1536x2048 + BiRefNet, 12 min). Fixed camera, face moves at most ~10 px over 4 s, lips stay closed (no Wav2Lip closed-mouth pass needed)
- [x] Earlier avatar `assets/fox2.json`: from your screen recording, seconds 9.3–11.8 (stillest window by frame-change + face-drift score), steadied so the face stays put (`--stabilize`, removed ~20 px sway), cut out with BiRefNet (`--matte`) and the idle mouth closed (`--closed-mouth`): `tools/prep_video.py assets/fox_src.mp4 assets/fox2 --crop 1032:1376:976:207 --start 9.3 --secs 2.5 --stabilize --matte --closed-mouth` (~7 min, needs `uv pip install -p .venv "rembg[cpu]"`). `assets/fox.json` is the earlier version with the original background
- [x] Transparent background: with an `alpha` avatar the stream carries the picture plus a strip below it with the cut-out mask at half size (top half left, bottom half right): 1536×2560 H.264 at ~12 Mbps for 2K (bitrate ≈ 0.12 bit/pixel) and the page recombines them in WebGL over whatever is behind it (`#stage` background in `static/index.html`)
- [x] Sharper mouth: Real-ESRGAN `realesr-general-x4v3` (BSD-3, `tools/convert_esrgan.py`) upscales the generated lower face 4× before blending; 4.5 ms/frame on the iGPU (`SR_DEVICE`, default GPU; `SR_MODEL=` turns it off). With half-body framing the 96 px mouth is stretched ~2× instead of ~5×
- [x] WebRTC (`src/stream.rs`, webrtc-rs + openh264 + libopus): one continuous 25 fps stream per visitor. A single frame clock drives the idle loop, schedules each sentence's audio and lip-syncs it against exactly the loop frames it plays over, so there is no jump between idle and talking. Signalling and chat text stay on the WebSocket; host candidates only (no STUN, nothing leaves the LAN)
- [x] Cloned voice, real time (recommended for Mandarin): GPT-SoVITS v2Pro zero-shot clone of `assets/voice/ref.wav`, run as a local service (PyTorch CPU, ~1.8x real time alone, ~1x inside the busy kiosk) that the server calls per sentence. Start `tools/gsv_serve.sh` (pinned to P-cores 0-7), then `TTS_URL=http://127.0.0.1:9880/tts ./run.sh` (server pinned to E-cores 8-19, Chinese prompt by default; `deploy/kiosk.sh` pins Chromium to the E-cores too). Without the pinning TTS drops to ~0.5x and sentences get 4-8 s gaps; with it: first speech ~4-6 s, gaps 0.5-1.6 s (the log prints `gap before sentence N` on the stream clock). Setup (one-time): `git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS third_party/GPT-SoVITS`, a Python 3.10 venv at `third_party/gsv-venv` with torch 2.6 CPU + its requirements + fastapi uvicorn python-multipart, `lj1995/GPT-SoVITS` files `chinese-hubert-base/ chinese-roberta-wwm-ext-large/ s1v3.ckpt v2Pro/s2Gv2Pro.pth sv/` into `GPT_SoVITS/pretrained_models/`, `mkdir GPT_SoVITS/pretrained_models/fast_langdetect`; benchmark `tools/gsv_test.py`. Samples: `demo/voice-clone-zh-gptsovits-*.m4a`. Also tried: MeloTTS + OpenVoice v2 (`tools/openvoice_test.py`, 1.8x real time but slurred words, `demo/voice-clone-zh-openvoice-*.m4a`)
- [x] Cloned voice, Mandarin: Qwen3-TTS Base voice clone (OpenVINO GenAI nightly `Text2SpeechPipeline`; IR `paloik/Qwen3-TTS-12Hz-0.6B-Base-int4-mixed-ov` + `openvino_tokenizer.xml` made with openvino-tokenizers) from 6 s of the character's line in your clip (`assets/voice/ref.wav` + transcript `ref.txt`). Run: `TTS_MODEL=models/Qwen3-TTS-0.6B-Base-ov TTS_LANG=chinese ./run.sh` (persona 銀月, Chinese system prompt; sentences of 12+ characters split on Chinese punctuation, the first one also on `，`; TTS runs one sentence ahead of lip-sync; sampling settings from the model's `generation_config.json`, since greedy decoding gets stuck in silence; output capped at ~4 codec frames per character, inner pauses shortened to 200 ms, a silent result retried once). Speed: ~0.6-1.1x real time on this CPU depending on load (iGPU 0.3x; 1.7B model 0.8x), so first speech ~5-6 s and pauses of 1-2 s (up to ~7 s after a short first sentence) between sentences; samples in `demo/voice-clone-zh-*.m4a`, test with `tools/clone_voice_test.py`
- [x] Chat loop on the OpenVINO GenAI C API (`src/genai.rs`): Whisper-small → LLM (streamed) → Kokoro-82M, one sentence at a time
- [x] GPU/NPU: compute-runtime (ppa:kobuk-team/intel-graphics) + linux-npu-driver 1.39.1, user in `render` (needs re-login/reboot; until then run with `sg render -c ./run.sh`)
- [x] Barge-in: mic press or new message stops the reply and the stream is back on the idle loop in ~0.1–0.2 s
- [x] Hands-free mode: energy VAD in the page; paused while the avatar talks so it never hears itself
- [x] LLMs: Qwen3-1.7B (default, fastest). Qwen4-35B-A3B (`LLM_MODEL=models/Qwen4-35B-A3B-int4-ov`, the only Qwen4 size released; best answers, needs the OpenVINO 2027.0 nightly that `third_party/ov` points at, ~21 GB RAM, CPU only – it ran the iGPU out of memory). Qwen3.5-2B/4B tried: 2B invents services, 4B is slower than Qwen4
- [x] Desktop app, native window (`src/native.rs`, GPUI 0.2 from Zed): `avatar app` (also what a double-click runs). Frames and audio go straight from the frame clock to the window and speakers in the same process: no browser, H.264, Opus or WebRTC on the kiosk screen (slowest frame 6 ms vs ~35 ms with encoding). Same conversation code as the web page (`conversation()` in `src/main.rs`, in-process channels), text box with IME (`src/textinput.rs`), hold-to-talk and hands-free (cpal + the page's VAD, ported), `KIOSK=1` for full screen. The web page still serves phones on `PORT` (default 8090, `0` = off). Linux (Wayland/X11, Vulkan) and Windows (DirectX 11)
- [x] App bundles (`deploy/package.sh linux|windows`): `dist/Yinyue-<os>/` with the binary, the OpenVINO runtime, only the models in use, the fox7 avatar, the voice reference, the knowledge pack and GPT-SoVITS with its own Python, which the app starts and stops (`src/bundle.rs`; settings in `kiosk.env`, voice log in `logs/voice.log`). Linux bundle verified here (5.7 GB, started from another folder: its own Python and `lib/`). Windows is cross-built here with MinGW: GPUI patched to compile its shaders at startup (`patches/gpui`, D3DCompile instead of fxc.exe at build time), OpenVINO GenAI Windows archive in `third_party/ov-win`, Python from python-build-standalone with Windows wheels; **not run on Windows yet**
- [~] macOS (Apple Silicon): `deploy/package.sh macos` on a Mac → `dist/Yinyue-macos/` (OpenVINO GenAI macOS arm64 archive, everything on the CPU since OpenVINO has no Apple GPU/Neural Engine plugin, mouth upscaler off, PingFang SC). Built by CI on GitHub's M1 runners; **not run on a Mac yet**. Unsigned: `xattr -dr com.apple.quarantine Yinyue-macos` once
- [x] CI (`.github/workflows/`): `ci` builds and unit-tests on Linux and macOS and cross-builds the Windows exe on every push; `bundle` (Actions tab; give it a version such as `v0.2.0`, or push a `v*` tag, to publish a GitHub release once all three bundles built) runs `deploy/fetch.sh <os>` (OpenVINO archive, models, GPT-SoVITS + its pretrained models and Python venv, all pinned) and `deploy/package.sh <os>` for all three, archives split into 1.9 GB parts (`cat X.part-* > X`). The converted Wav2Lip/ESRGAN IR and copies of the OpenVINO nightly archives are on the `build-inputs` release
- [x] Knowledge pack (`assets/knowledge/fanren.md`, sources in `SOURCES.md`): 凡人修仙传 facts from public sources, in her own voice for the 银月 section, appended to the system prompt (`KNOWLEDGE=`, `""` = none; read per conversation, so edits apply to the next visitor)
- [~] Kiosk boot: `deploy/digital-human.service` (not enabled) + `deploy/kiosk.sh` (cage + Chromium, verified under headless cage only)

## Run
    ./run.sh 8080          # open http://localhost:8080 (mic needs localhost or HTTPS)
    LLM_DEVICE=GPU ASR_DEVICE=GPU OV_DEVICE=NPU ./run.sh   # offload models; TTS stays on CPU (8 s on GPU)
    AVATAR=assets/halfbody.json ./run.sh                    # other avatars: halfbody (stock), avatar (still image)
    TTS_URL=http://127.0.0.1:9880/tts LLM_DEVICE=GPU OV_DEVICE=NPU ./target/release/avatar app   # native window (+ web page on :8090)
    KIOSK=1 cage -- dist/Yinyue-linux/Yinyue                 # the packaged app full screen on a kiosk display
    deploy/package.sh linux      # -> dist/Yinyue-linux (+ .tar.zst);  deploy/package.sh windows -> dist/Yinyue-windows (+ .zip)
Your own avatar: `.venv/bin/python tools/prep_video.py clip.mp4 assets/me --crop W:H:X:Y --secs 6` (face toward camera, little motion; add `--closed-mouth` if they talk in the clip), then `AVATAR=assets/me.json ./run.sh`.
Offline check: `./target/release/avatar render assets/halfbody.json in.wav out.mp4` (ffmpeg via `mise use -g ffmpeg`)
Tests (server running): `cargo test`; `.venv/bin/python tools/ws_smoke.py ws://localhost:8080/ws assets/question.wav` (text protocol, ASR, barge-in);
`tools/browser_smoke.py <url> assets/question.wav shot.png` (WebRTC plays, hold-to-talk, time to speech, barge-in); `tools/handsfree_smoke.py <url> assets/question.wav shot.png` (VAD, phone width);
`tools/record_demo.py <url> assets/question.wav out.mp4 shot.png` (demo video with sound, see `demo/`)
Soak / stress: `taskset -c 8-19 .venv/bin/python tools/soak.py <url> <minutes> <clients> out.csv` (N pages keep asking; received fps, drops, freezes, CPU/memory per process)

## Monitoring (OpenTelemetry + Grafana LGTM)
    deploy/lgtm.sh   # one container: Grafana :3000 (login admin / ~/.config/kiosk/grafana-admin-password), OTLP :4318; both localhost only
    sudo tailscale serve --bg --https=3000 http://127.0.0.1:3000   # Grafana on the tailnet: https://<machine>.<tailnet>.ts.net:3000
    sudo tailscale serve --bg --https=8443 http://127.0.0.1:8080   # kiosk on the tailnet over HTTPS (the mic needs HTTPS)
    export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 NO_PROXY=127.0.0.1,localhost
    taskset -c 8-19 .venv/bin/python tools/host_metrics.py &   # CPU per process, P/E-core load, iGPU per process, NPU powered time
    ./run.sh                                          # server sends metrics, one trace per turn (asr/llm/tts/lipsync spans) and its log
Dashboard "Kiosk: stream, models, NPU" at http://localhost:3000/d/kiosk (deploy/grafana/kiosk.json): streamed fps, frame build time,
lag, frames without lip-sync, first audio, gaps, TTS/lip-sync speed, NPU busy/powered/memory, inference share per model and device,
iGPU per process, CPU and memory per process, server log (Loki) and turn traces (Tempo). Telemetry is off unless the endpoint is set.
NPU busy is measured in the server (time inside NPU inferences): kernel 6.8's intel_vpu driver has no busy counter (newer kernels add npu_busy_time_us in sysfs).

## One-time setup (already done here)
    deploy/fetch.sh linux   # fresh clone: downloads everything below that the app and bundles need (linux|windows|macos)
    # runtime: OpenVINO GenAI 2027.0 nightly archive -> third_party/ov (linked by build.rs, RPATH); 2026.5 also works without Qwen4
    curl -LO https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/2027.0.0.0.dev20261203/openvino_genai_ubuntu24_2027.0.0.0.dev20261203_x86_64.tar.gz
    sudo apt install libopus-dev; mise use -g cmake ffmpeg
    # models (prebuilt IR) -> models/<name>: OpenVINO/Qwen3-1.7B-int4-ov, OpenVINO/whisper-small-int8-ov, OpenVINO/Kokoro-82M-int8-ov, optional OpenVINO/Qwen4-35B-A3B-int4-ov
    uv venv .venv && uv pip install -p .venv openvino openvino-genai torch "opencv-python-headless<5" librosa huggingface_hub websockets playwright
    git clone https://github.com/Rudrabha/Wav2Lip third_party/Wav2Lip
    .venv/bin/python tools/convert_wav2lip.py; .venv/bin/python tools/convert_esrgan.py   # needs models/src/*.pth
    .venv/bin/python tools/prep_video.py assets/halfbody_src.mp4 assets/halfbody --crop 810:1080:950:0 --start 0.5 --secs 6

## Measured (Core Ultra 7 265)
Lip-sync, 8 s of audio: 62 fps CPU without upscaler; 41 fps CPU + upscaler on GPU; 46 fps NPU + upscaler (real time is 25).
Stream: 25 fps, 0 packets lost on localhost (2K: ~0.5 core idle; loop frames decoded once at startup, ~12 MB each, 2.2 GB for fox3), browser jitter buffer ~20 ms video / ~50 ms audio; media thread 10 ms per frame.
Time to first speech (Qwen3-1.7B): typed ~1.8 s; spoken ~3.3 s after releasing the mic (ASR 0.6 + LLM 1.2 + TTS 1.2 + 0.3 lead).
WebRTC adds the 0.32 s lip-sync lead; TTS of the first sentence is the biggest single cost. Qwen4: ~7.5 s.
