#!/usr/bin/env bash
# Start the digital-human server. Devices per model: OV_DEVICE (lipsync), SR_DEVICE (mouth upscaler, default GPU),
# LLM_DEVICE, ASR_DEVICE, TTS_DEVICE = CPU|GPU|NPU. AVATAR=assets/fox.json (with background), halfbody.json (stock sample) or avatar.json (still image).
cd "$(dirname "$0")"
export PATH=$HOME/.cargo/bin:$PATH  # OpenVINO libs are found via RPATH (build.rs)
command -v mise >/dev/null && eval "$(mise env -s bash)"  # cmake for the bundled Opus build
# With the GPT-SoVITS service (TTS_URL) on the P-cores 0-7, keep this server on the E-cores so TTS keeps real-time speed.
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"  # telemetry goes to the local collector, not the proxy
pin=(); [ -n "$TTS_URL" ] && pin=(taskset -c "${KIOSK_CPUS:-8-19}")
cargo build --release -q && exec "${pin[@]}" ./target/release/avatar serve "${AVATAR:-assets/fox7.json}" "${1:-8080}"
