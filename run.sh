#!/usr/bin/env bash
# Single-command launcher for 銀月 (macOS + Linux).
# Usage:
#   ./run.sh                     # build if needed and launch desktop app (auto-starts GPT-SoVITS)
#   ./run.sh app [avatar.json]   # same, with optional avatar path
#   ./run.sh serve [port]        # build if needed and run web server (default port 8080)
#   ./run.sh 8080                # shorthand for: ./run.sh serve 8080
#   ./run.sh check [avatar.json] # build if needed and run runtime prerequisite check
# Env: OV_DEVICE, LLM_DEVICE, ASR_DEVICE, SR_DEVICE (AUTO|CPU|GPU|NPU), AVATAR, PORT, TTS_URL, TTS_THREADS, KIOSK_CPUS.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"  # OpenVINO libs are found via RPATH (build.rs)
command -v mise >/dev/null 2>&1 && eval "$(mise env -s bash)"  # cmake for the bundled Opus build
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"  # local TTS / telemetry bypasses HTTP proxy

# Fast build prerequisite check (fails early with exact fix hints instead of cryptic build errors)
./deploy/prereq.sh --build-only --quiet

# On macOS, default TTS thread env to P-core count (avoids E-core contention on Apple Silicon)
if [ "$(uname -s)" = Darwin ]; then
  pcores=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || true)
  if [ -n "$pcores" ] && [ "$pcores" -gt 0 ] 2>/dev/null; then
    export TTS_THREADS="${TTS_THREADS:-$pcores}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$TTS_THREADS}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$TTS_THREADS}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$TTS_THREADS}"
    export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-$TTS_THREADS}"
    export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$TTS_THREADS}"
  fi
fi

run_serve() {
  local port="$1"
  cargo build --release -q
  # On Linux with GPT-SoVITS pinned to P-cores, keep the web server on E-cores so TTS stays real-time
  if [ "$(uname -s)" = Linux ] && [ -n "${TTS_URL:-}" ] && command -v taskset >/dev/null 2>&1; then
    exec taskset -c "${KIOSK_CPUS:-8-19}" ./target/release/avatar serve "${AVATAR:-assets/fox7.json}" "$port"
  fi
  exec ./target/release/avatar serve "${AVATAR:-assets/fox7.json}" "$port"
}

CMD="${1:-app}"
case "$CMD" in
  -h|--help)
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
  app)
    shift || true
    cargo build --release -q
    exec ./target/release/avatar app ${1+"$@"}
    ;;
  check)
    shift || true
    cargo build --release -q
    exec ./target/release/avatar check ${1+"$@"}
    ;;
  serve)
    shift || true
    run_serve "${1:-8080}"
    ;;
  *)
    case "$CMD" in
      *[!0-9]*)
        echo "usage: ./run.sh [app [avatar.json] | serve [port] | check [avatar.json] | <port>]" >&2
        exit 2
        ;;
    esac
    run_serve "$CMD"
    ;;
esac
