# Digital human kiosk (100% Rust — Metal GPU + OpenVINO, Zero Python)

Streaming Wav2Lip lip-sync on a half-body idle loop with a native [Rune](https://github.com/anomalyco/rune) desktop app and WebRTC (H.264 + Opus) web UI for LAN phones. Runs **100% in-process in a single Rust binary with zero Python runtime or scripts**.

## Architecture
- **Lip-sync (`src/lipsync.rs`, `src/mel.rs`, `src/ov.rs`)**: streaming Mel features + Wav2Lip GAN OpenVINO IR + feathered lower-face blend; optional Real-ESRGAN x4 mouth upscaler on Intel GPU/NPU (`SR_MODEL=models/esrgan_x4.xml`).
- **Voice Activity (`src/vad.rs`)**: Silero VAD v5 (`models/silero_vad.{xml,bin}`, 659 KB OpenVINO IR) with automatic energy-RMS fallback.
- **Speech Recognition (`src/asr.rs`)**: pure-Rust SenseVoiceSmall INT8 (`models/sensevoice-small-int8-ov`, ~80–190 ms CPU, ~10× faster than Whisper), with automatic Whisper fallback or external `ASR_URL`.
- **LLM & Cloned Voice**:
  - **macOS (Apple Silicon, `src/metal.rs`)**: pure-Rust in-process Metal GPU via Candle (`Qwen3-1.7B-Q4_K_M.gguf` streaming ChatML + `talechime-qwen3-tts` `Qwen3-TTS-12Hz-0.6B-Base` zero-shot ICL clone of `assets/voice/ref.wav`). No Xcode.app or Python needed.
  - **Linux & Windows (`src/genai.rs`)**: pure-Rust in-process OpenVINO GenAI C API (`Qwen3-1.7B-int4-ov` + `Qwen3-TTS-0.6B-Base-ov` mixed-precision INT4/INT8/FP16 zero-shot clone of `assets/voice/ref.wav`, with `AUTO` NPU/GPU/CPU device fallback and `OV_CACHE_DIR` model caching).
  - **External overrides**: optional `LLM_URL` (OpenAI SSE), `TTS_URL`, and `ASR_URL`.
- **Smart Knowledge Pack (`assets/knowledge/fanren.md`)**: per-turn section selection (`KNOWLEDGE_FULL=1` for full file, `KNOWLEDGE=` to disable) cuts prompt prefill 3–7×; first spoken clause splits at 6+ chars so speech starts immediately.
- **Native Desktop App & Single-Click Bundles (`src/native.rs`, `src/bundle.rs`, `src/prereq.rs`, `deploy/package.sh`)**:
  - Opens the Rune GPU window immediately on a dedicated **Preflight Check** first screen (Hardware, Models & Assets, Connections) that verifies OpenVINO/Metal devices, RAM, audio I/O, local models, web port, and external endpoint reachability before entering the animated Avatar screen (`Pixels` zero-rebuild streaming, built-in CJK IME `TextEdit`, headless UI & offscreen snapshot tests; auto-enters in `KIOSK=1` fullscreen mode).
  - **macOS**: `Yinyue.app` (`Info.plist`, generated `AppIcon.icns`, ad-hoc signed, logs/cache in `~/Library/Application Support/Yinyue`) + one-click `Install-Yinyue.command`.
  - **Linux**: `Yinyue` + `Yinyue.desktop` + `install-desktop.sh`.
  - **Windows**: console-less `Yinyue.exe` + `Install-Shortcut.ps1`.
- **CI (`.github/workflows/`)**: `ci.yml` builds & tests on Linux, macOS, and Windows MinGW cross-compile on every push; `bundle.yml` builds release bundles for all three platforms with zero Python dependencies.

## Quick Start
```bash
./deploy/fetch.sh linux        # first time only: fetch OpenVINO SDK & models (or macos / windows)
./run.sh                       # build if needed and launch desktop app (opens on the Preflight Check screen)
./run.sh check                 # optional CLI prerequisite check for headless / CI
./run.sh serve 8080            # web server mode on http://localhost:8080 (shorthand: ./run.sh 8080)
```

## Packaging & Tests
```bash
cargo test --release
deploy/package.sh macos        # -> dist/Yinyue-macos/Yinyue.app (+ Install-Yinyue.command, .tar.gz)
deploy/package.sh linux        # -> dist/Yinyue-linux/ (+ Yinyue.desktop, install-desktop.sh, .tar.zst)
deploy/package.sh windows      # -> dist/Yinyue-windows/ (+ Yinyue.exe, Install-Shortcut.ps1, .zip)
./target/release/avatar render assets/fox9.json in.wav out.mp4   # offline lip-sync render (needs ffmpeg)
```

## Environment Variables
- `BACKEND=auto|metal|openvino` (default `auto`: uses Rust Metal GPU on Apple Silicon when GGUF/Qwen3-TTS weights are present)
- `OV_DEVICE`, `LLM_DEVICE`, `ASR_DEVICE`, `SR_DEVICE`, `TTS_DEVICE`: `AUTO`, `CPU`, `GPU`, or `NPU`
- `OV_CACHE_DIR=cache` (`""` = off), `SR_MODEL=` (`""` = off), `KNOWLEDGE_FULL=1`, `PORT=8090` (`0` = off), `KIOSK=1`
- `METAL_LLM_MODEL`, `METAL_LLM_TOKENIZER`, `METAL_TTS_MODEL`, `LLM_MODEL`, `ASR_MODEL`, `TTS_MODEL`, `VAD_MODEL`, `W2L_MODEL`, `AVATAR`, `VOICE`, `KNOWLEDGE`
- `LLM_URL`, `LLM_API_MODEL`, `LLM_API_KEY`, `TTS_URL`, `ASR_URL` (optional external HTTP backends)
- `OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318` (optional OpenTelemetry traces/metrics/logs; Grafana dashboard in `deploy/grafana/kiosk.json`)
