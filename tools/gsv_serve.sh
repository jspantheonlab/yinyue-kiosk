#!/usr/bin/env bash
# Run the GPT-SoVITS voice-clone TTS service on 127.0.0.1:9880 for the kiosk (TTS_URL=http://127.0.0.1:9880/tts).
# Setup: see README "Cloned voice (GPT-SoVITS)".
cd "$(dirname "$0")/../third_party/GPT-SoVITS"
cp ../../deploy/gsv_tts.yaml /tmp/gsv_tts.$$.yaml  # api_v2 rewrites its config file
# P-cores only: with threads spread onto busy E-cores it drops below real time (the kiosk runs on 8-19)
exec taskset -c "${TTS_CPUS:-0-7}" ../gsv-venv/bin/python api_v2.py -a 127.0.0.1 -p "${1:-9880}" -c /tmp/gsv_tts.$$.yaml
