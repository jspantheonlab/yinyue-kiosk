#!/usr/bin/env bash
# Check developer build and runtime prerequisites (macOS arm64/x86_64 + Linux x86_64; zero Python required).
# Usage: deploy/prereq.sh [--build-only] [--fix] [--quiet]
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD_ONLY=0
FIX=0
QUIET=0
for arg in ${1+"$@"}; do
  case "$arg" in
    --build-only) BUILD_ONLY=1 ;;
    --fix)        FIX=1 ;;
    --quiet)      QUIET=1 ;;
    -h|--help)
      echo "usage: deploy/prereq.sh [--build-only] [--fix] [--quiet]"
      echo "  --build-only  check build toolchain and OpenVINO SDK only"
      echo "  --fix         auto-install missing fetchable pieces via mise / deploy/fetch.sh"
      echo "  --quiet       only print warnings and failures"
      exit 0
      ;;
    *) echo "unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done

export PATH="$HOME/.cargo/bin:$PATH"
if command -v mise >/dev/null 2>&1; then
  eval "$(mise env -s bash)" || true
fi

WARN=0
FAIL=0
ok()   { [ "$QUIET" = 1 ] || printf '[OK]   %s\n' "$*"; }
warn() { WARN=$((WARN + 1)); printf '[WARN] %s\n' "$*"; }
fail() { FAIL=$((FAIL + 1)); printf '[FAIL] %s\n' "$*"; }

UNAME_S="$(uname -s)"
UNAME_M="$(uname -m)"
FETCH_OS=linux
case "$UNAME_S" in
  Darwin)
    FETCH_OS=macos
    if [ "$UNAME_M" = arm64 ]; then ok "OS: macOS arm64"
    else warn "OS: macOS $UNAME_M (deploy/fetch.sh macos targets arm64)"; fi
    ;;
  Linux)
    FETCH_OS=linux
    if [ "$UNAME_M" = x86_64 ]; then ok "OS: Linux x86_64"
    else warn "OS: Linux $UNAME_M (deploy/fetch.sh linux targets x86_64)"; fi
    ;;
  *) warn "OS: $UNAME_S $UNAME_M (for Windows, use deploy/prereq.ps1)" ;;
esac

try_mise() {
  local tool="$1"
  if [ "$FIX" = 1 ] && command -v mise >/dev/null 2>&1; then
    echo "       -> installing $tool via mise..."
    mise use -g "$tool" && eval "$(mise env -s bash)" || true
  fi
}

check_rust() {
  if command -v rustc >/dev/null 2>&1 && command -v cargo >/dev/null 2>&1; then
    local ver maj min
    ver="$(rustc --version | awk '{print $2}')"
    IFS='.' read -r maj min _ <<< "${ver%%-*}"
    if [ "${maj:-0}" -gt 1 ] || { [ "${maj:-0}" -eq 1 ] && [ "${min:-0}" -ge 89 ]; }; then
      ok "rustc $ver + cargo"
      return 0
    fi
    if [ "$FIX" = 1 ] && command -v rustup >/dev/null 2>&1; then
      echo "       -> updating rust toolchain via rustup..."
      rustup update stable || true
      ver="$(rustc --version | awk '{print $2}')"
      IFS='.' read -r maj min _ <<< "${ver%%-*}"
      if [ "${maj:-0}" -gt 1 ] || { [ "${maj:-0}" -eq 1 ] && [ "${min:-0}" -ge 89 ]; }; then
        ok "rustc $ver + cargo"
        return 0
      fi
    fi
    fail "rustc $ver is too old (>= 1.89 required)  ->  rustup update stable"
  else
    fail "rustc/cargo missing (>= 1.89 required)  ->  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
  fi
}
check_rust

if ! command -v cmake >/dev/null 2>&1; then try_mise cmake; fi
if command -v cmake >/dev/null 2>&1; then
  ok "cmake ($(cmake --version | head -1))"
else
  if [ "$UNAME_S" = Darwin ]; then fail "cmake missing (needed by opus)  ->  mise use -g cmake  (or: brew install cmake)"
  else fail "cmake missing (needed by opus)  ->  mise use -g cmake  (or: sudo apt install -y cmake)"; fi
fi

for tool in curl tar; do
  if command -v "$tool" >/dev/null 2>&1; then ok "$tool"
  else
    if [ "$UNAME_S" = Darwin ]; then fail "$tool missing  ->  xcode-select --install"
    else fail "$tool missing  ->  sudo apt install -y $tool"; fi
  fi
done

if command -v ffmpeg >/dev/null 2>&1; then
  ok "ffmpeg (optional, for offline render)"
else
  warn "ffmpeg missing (optional, only for 'avatar render')"
fi

if [ "$UNAME_S" = Darwin ]; then
  if clt="$(xcode-select -p 2>/dev/null)"; then
    ok "Xcode Command Line Tools ($clt; full Xcode.app not needed)"
  else
    fail "Xcode Command Line Tools missing  ->  xcode-select --install"
  fi
elif [ "$UNAME_S" = Linux ]; then
  APT_HINT="sudo apt install -y pkg-config libasound2-dev libfontconfig-dev libssl-dev libwayland-dev libx11-xcb-dev libxcb1-dev libxkbcommon-dev libxkbcommon-x11-dev libvulkan-dev"
  if ! command -v pkg-config >/dev/null 2>&1; then
    fail "pkg-config missing  ->  $APT_HINT"
  else
    MISSING_LIBS=""
    for lib in alsa fontconfig openssl wayland-client xkbcommon; do
      if ! pkg-config --exists "$lib" 2>/dev/null; then
        MISSING_LIBS="${MISSING_LIBS:+$MISSING_LIBS, }$lib"
      fi
    done
    # GPUI loads Vulkan at runtime (ash/libloading): only libvulkan.so.1 is needed, not the headers
    if ! pkg-config --exists vulkan 2>/dev/null && ! ldconfig -p 2>/dev/null | grep 'libvulkan\.so\.1' >/dev/null; then
      MISSING_LIBS="${MISSING_LIBS:+$MISSING_LIBS, }vulkan (libvulkan1)"
    fi
    if [ -z "$MISSING_LIBS" ]; then ok "Linux dev libraries (alsa, fontconfig, openssl, wayland-client, xkbcommon, vulkan)"
    else fail "Missing Linux dev libs ($MISSING_LIBS)  ->  $APT_HINT"; fi
  fi
fi

OV_ROOT="${OPENVINO_INSTALL_DIR:-third_party/ov}"
USE_METAL=0
if [ "$UNAME_S" = Darwin ] && [ "$UNAME_M" = arm64 ] && [ "${MACOS_BACKEND:-auto}" != openvino ]; then
  USE_METAL=1
fi

need_fetch() {
  [ -d "$OV_ROOT/runtime" ] || return 0
  [ "$BUILD_ONLY" = 1 ] && return 1
  [ -s models/wav2lip_gan.xml ] && [ -s models/wav2lip_gan.bin ] || return 0
  [ -s models/sensevoice-small-int8-ov/openvino_model.xml ] || [ -d models/whisper-small-int8-ov ] || return 0
  if [ "$USE_METAL" = 1 ]; then
    [ -s models/Qwen3-1.7B-Q4_K_M.gguf ] && [ -s models/Qwen3-1.7B-tokenizer.json ] && [ -s models/Qwen3-TTS-12Hz-0.6B-Base/model.safetensors ] || return 0
    return 1
  fi
  [ -s models/Qwen3-1.7B-int4-ov/openvino_model.xml ] && [ -s models/Qwen3-TTS-0.6B-Base-ov/openvino_talker_model.xml ] || return 0
  return 1
}

if [ "$FIX" = 1 ] && need_fetch; then
  if [ "$BUILD_ONLY" = 1 ]; then
    ./deploy/fetch.sh "$FETCH_OS" --ov-only || true
  else
    ./deploy/fetch.sh "$FETCH_OS" || true
  fi
fi

if [ -d "$OV_ROOT/runtime" ]; then ok "OpenVINO SDK ($OV_ROOT)"
else fail "OpenVINO SDK missing at $OV_ROOT  ->  ./deploy/fetch.sh $FETCH_OS --ov-only"; fi

if [ "$BUILD_ONLY" = 0 ]; then
  if [ -s models/wav2lip_gan.xml ] && [ -s models/wav2lip_gan.bin ]; then ok "models/wav2lip_gan.{xml,bin}"
  else fail "models/wav2lip_gan.{xml,bin} missing  ->  ./deploy/fetch.sh $FETCH_OS"; fi

  if [ -s models/silero_vad.xml ] && [ -s models/silero_vad.bin ]; then ok "models/silero_vad.{xml,bin} (Silero VAD v5)"
  else warn "models/silero_vad.{xml,bin} missing (will fall back to energy RMS VAD)  ->  ./deploy/fetch.sh $FETCH_OS"; fi

  if [ -s models/sensevoice-small-int8-ov/openvino_model.xml ] && [ -s models/sensevoice-small-int8-ov/tokens.txt ]; then
    ok "models/sensevoice-small-int8-ov (SenseVoiceSmall INT8 ASR)"
  elif [ -d models/whisper-small-int8-ov ]; then
    ok "models/whisper-small-int8-ov (Whisper fallback ASR)"
  else
    fail "ASR model missing  ->  ./deploy/fetch.sh $FETCH_OS"
  fi

  if [ "$USE_METAL" = 1 ]; then
    if [ -s models/Qwen3-1.7B-Q4_K_M.gguf ] && [ -s models/Qwen3-1.7B-tokenizer.json ]; then
      ok "models/Qwen3-1.7B-Q4_K_M.gguf (Rust Metal GPU LLM)"
    else
      fail "models/Qwen3-1.7B-Q4_K_M.gguf missing  ->  ./deploy/fetch.sh macos"
    fi
    if [ -s models/Qwen3-TTS-12Hz-0.6B-Base/model.safetensors ]; then
      ok "models/Qwen3-TTS-12Hz-0.6B-Base (Rust Metal GPU Qwen3-TTS)"
    else
      fail "models/Qwen3-TTS-12Hz-0.6B-Base missing  ->  ./deploy/fetch.sh macos"
    fi
  else
    if [ -s models/Qwen3-1.7B-int4-ov/openvino_model.xml ]; then ok "models/Qwen3-1.7B-int4-ov"
    else fail "models/Qwen3-1.7B-int4-ov missing  ->  ./deploy/fetch.sh $FETCH_OS"; fi

    if [ -s models/Qwen3-TTS-0.6B-Base-ov/openvino_talker_model.xml ]; then ok "models/Qwen3-TTS-0.6B-Base-ov (OpenVINO Qwen3-TTS)"
    else fail "models/Qwen3-TTS-0.6B-Base-ov missing  ->  ./deploy/fetch.sh $FETCH_OS"; fi
  fi
fi

if [ "$FAIL" -gt 0 ]; then
  printf 'Prerequisite check failed: %d error(s), %d warning(s). Re-run with --fix or run the commands above.\n' "$FAIL" "$WARN"
  exit 1
fi
[ "$QUIET" = 1 ] || printf 'All required prerequisites satisfied (%d warning(s)).\n' "$WARN"
exit 0
