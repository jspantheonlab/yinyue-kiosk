#!/usr/bin/env bash
# Run the GPT-SoVITS voice-clone TTS service on 127.0.0.1:9880 for the kiosk (TTS_URL=http://127.0.0.1:9880/tts).
# Cross-platform: pins to P-cores via taskset on Linux, or caps threads to P-cores via sysctl on macOS.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
GSV="$ROOT/third_party/GPT-SoVITS"
[ -f "$GSV/api_v2.py" ] || { echo "missing $GSV/api_v2.py (run ./deploy/fetch.sh)" >&2; exit 1; }

PY="$ROOT/third_party/gsv-venv/bin/python"
[ -x "$PY" ] || PY="$ROOT/third_party/gsv-venv/bin/python3"
[ -x "$PY" ] || PY="$(command -v python3 2>/dev/null || true)"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "missing third_party/gsv-venv/bin/python (run ./deploy/fetch.sh)" >&2; exit 1; }

CFG="/tmp/gsv_tts.$$.yaml"
cp "$ROOT/deploy/gsv_tts.yaml" "$CFG"  # api_v2 rewrites its config file
export PYTHONUTF8=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

OS="$(uname -s)"
if [ "$OS" = Darwin ]; then
  # P-cores only on Apple Silicon: avoids E-core contention (+62% faster synthesis on M4)
  pcores=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || true)
  threads="${TTS_THREADS:-$pcores}"
  if [ -n "$threads" ] && [ "$threads" -gt 0 ] 2>/dev/null; then
    export OMP_NUM_THREADS="$threads"
    export OPENBLAS_NUM_THREADS="$threads"
    export MKL_NUM_THREADS="$threads"
    export VECLIB_MAXIMUM_THREADS="$threads"
    export NUMEXPR_NUM_THREADS="$threads"
  fi
fi

cd "$GSV"
if [ "$OS" = Linux ] && command -v taskset >/dev/null 2>&1; then
  # P-cores only on hybrid Intel CPUs: with threads spread onto busy E-cores it drops below real time
  exec taskset -c "${TTS_CPUS:-0-7}" "$PY" api_v2.py -a 127.0.0.1 -p "${1:-9880}" -c "$CFG"
fi
exec "$PY" api_v2.py -a 127.0.0.1 -p "${1:-9880}" -c "$CFG"
