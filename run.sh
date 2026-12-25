#!/usr/bin/env bash
# Single-command launcher for 銀月 (macOS + Linux, 100% pure Rust, zero Python).
# Usage:
#   ./run.sh                     # build if needed and launch desktop app
#   ./run.sh app [avatar.json]   # same, with optional avatar path
#   ./run.sh serve [port]        # build if needed and run web server (default port 8080)
#   ./run.sh 8080                # shorthand for: ./run.sh serve 8080
#   ./run.sh check [avatar.json] # build if needed and run runtime prerequisite check
# Env: BACKEND (auto|metal|openvino), OV_DEVICE, LLM_DEVICE, ASR_DEVICE, SR_DEVICE, TTS_DEVICE, AVATAR, PORT.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
command -v mise >/dev/null 2>&1 && eval "$(mise env -s bash)"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"

./deploy/prereq.sh --build-only --quiet

run_serve() {
  local port="$1"
  cargo build --release -q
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
