#!/usr/bin/env bash
# Check developer build and runtime prerequisites (macOS arm64/x86_64 + Linux x86_64).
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
    if [ "$UNAME_M" = arm64 ]; then
      ok "OS: macOS arm64"
    elif [ "$UNAME_M" = x86_64 ]; then
      warn "OS: macOS x86_64 (deploy/fetch.sh macos fetches arm64 OpenVINO; set OPENVINO_INSTALL_DIR for x86_64)"
    else
      warn "OS: macOS $UNAME_M"
    fi
    ;;
  Linux)
    FETCH_OS=linux
    if [ "$UNAME_M" = x86_64 ]; then
      ok "OS: Linux x86_64"
    else
      warn "OS: Linux $UNAME_M (deploy/fetch.sh linux fetches x86_64 OpenVINO)"
    fi
    ;;
  *)
    warn "OS: $UNAME_S $UNAME_M (for Windows, use deploy/prereq.ps1)"
    ;;
esac

try_mise() {
  local tool="$1"
  if [ "$FIX" = 1 ] && command -v mise >/dev/null 2>&1; then
    echo "       -> installing $tool via mise..."
    mise use -g "$tool" && eval "$(mise env -s bash)" || true
  fi
}

# 1. Rust toolchain (edition 2024 requires >= 1.85)
check_rust() {
  if command -v rustc >/dev/null 2>&1 && command -v cargo >/dev/null 2>&1; then
    local ver maj min
    ver="$(rustc --version | awk '{print $2}')"
    IFS='.' read -r maj min _ <<< "${ver%%-*}"
    if [ "${maj:-0}" -gt 1 ] || { [ "${maj:-0}" -eq 1 ] && [ "${min:-0}" -ge 85 ]; }; then
      ok "rustc $ver + cargo"
      return 0
    fi
    if [ "$FIX" = 1 ] && command -v rustup >/dev/null 2>&1; then
      echo "       -> updating rust toolchain via rustup..."
      rustup update stable || true
      ver="$(rustc --version | awk '{print $2}')"
      IFS='.' read -r maj min _ <<< "${ver%%-*}"
      if [ "${maj:-0}" -gt 1 ] || { [ "${maj:-0}" -eq 1 ] && [ "${min:-0}" -ge 85 ]; }; then
        ok "rustc $ver + cargo"
        return 0
      fi
    fi
    fail "rustc $ver is too old (edition 2024 requires >= 1.85)  ->  rustup update stable"
  else
    fail "rustc/cargo missing (>= 1.85 required)  ->  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
  fi
}
check_rust

# 2. cmake (needed to build bundled opus)
if ! command -v cmake >/dev/null 2>&1; then try_mise cmake; fi
if command -v cmake >/dev/null 2>&1; then
  ok "cmake ($(cmake --version | head -1))"
else
  if [ "$UNAME_S" = Darwin ]; then
    fail "cmake missing (needed by opus)  ->  mise use -g cmake  (or: brew install cmake)"
  else
    fail "cmake missing (needed by opus)  ->  mise use -g cmake  (or: sudo apt install -y cmake)"
  fi
fi

# 3. uv (Python venv & Hugging Face model downloads)
if ! command -v uv >/dev/null 2>&1; then try_mise uv; fi
if command -v uv >/dev/null 2>&1; then
  ok "uv ($(uv --version))"
else
  fail "uv missing  ->  curl -LsSf https://astral.sh/uv/install.sh | sh  (or: mise use -g uv)"
fi

# 4. Core host tools: git, curl, unzip
for tool in git curl unzip; do
  if command -v "$tool" >/dev/null 2>&1; then
    ok "$tool"
  else
    if [ "$UNAME_S" = Darwin ]; then
      fail "$tool missing  ->  xcode-select --install  (or: brew install $tool)"
    else
      fail "$tool missing  ->  sudo apt install -y $tool"
    fi
  fi
done

# 5. ffmpeg (optional, warn only)
if command -v ffmpeg >/dev/null 2>&1; then
  ok "ffmpeg (optional, for offline render)"
else
  if [ "$UNAME_S" = Darwin ]; then
    warn "ffmpeg missing (optional, only for 'avatar render')  ->  mise use -g ffmpeg  (or: brew install ffmpeg)"
  else
    warn "ffmpeg missing (optional, only for 'avatar render')  ->  mise use -g ffmpeg  (or: sudo apt install -y ffmpeg)"
  fi
fi

# 6. Platform build dependencies
if [ "$UNAME_S" = Darwin ]; then
  if clt="$(xcode-select -p 2>/dev/null)"; then
    ok "Xcode Command Line Tools ($clt; full Xcode.app not needed)"
  else
    fail "Xcode Command Line Tools missing (full Xcode.app is NOT needed)  ->  xcode-select --install"
  fi
elif [ "$UNAME_S" = Linux ]; then
  APT_HINT="sudo apt install -y pkg-config libasound2-dev libfontconfig-dev libssl-dev libwayland-dev libx11-xcb-dev libxcb1-dev libxkbcommon-dev libxkbcommon-x11-dev libvulkan-dev"
  if ! command -v pkg-config >/dev/null 2>&1; then
    fail "pkg-config missing  ->  $APT_HINT"
  else
    MISSING_LIBS=""
    for lib in alsa fontconfig openssl wayland-client xkbcommon vulkan; do
      if ! pkg-config --exists "$lib" 2>/dev/null; then
        MISSING_LIBS="${MISSING_LIBS:+$MISSING_LIBS, }$lib"
      fi
    done
    if [ -z "$MISSING_LIBS" ]; then
      ok "Linux dev libraries (alsa, fontconfig, openssl, wayland-client, xkbcommon, vulkan)"
    else
      fail "Missing Linux dev libs ($MISSING_LIBS)  ->  $APT_HINT"
    fi
  fi
fi

# 7. OpenVINO SDK + repo runtime assets (auto-fetchable with --fix)
OV_ROOT="${OPENVINO_INSTALL_DIR:-third_party/ov}"
GSV="third_party/GPT-SoVITS"
GSV_REQUIRED=(
  "GPT_SoVITS/pretrained_models/chinese-hubert-base/pytorch_model.bin"
  "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin"
  "GPT_SoVITS/pretrained_models/s1v3.ckpt"
  "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth"
  "GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt"
  "GPT_SoVITS/pretrained_models/fast_langdetect/lid.176.bin"
  "GPT_SoVITS/text/G2PWModel/g2pW.onnx"
)

USE_MLX=0
if [ "$UNAME_S" = Darwin ] && [ "$UNAME_M" = arm64 ] && [ "${MACOS_BACKEND:-auto}" != openvino ]; then
  if [ -x third_party/mlx-venv/bin/python ] || [ -x third_party/mlx-venv/bin/python3 ] || [ ! -f "$GSV/api_v2.py" ]; then
    USE_MLX=1
  fi
fi

need_fetch() {
  [ -d "$OV_ROOT/runtime" ] || return 0
  [ "$BUILD_ONLY" = 1 ] && return 1
  [ -s models/wav2lip_gan.xml ] && [ -s models/wav2lip_gan.bin ] || return 0
  [ -s models/sensevoice-small-int8-ov/openvino_model.xml ] || [ -d models/whisper-small-int8-ov ] || return 0
  if [ "$USE_MLX" = 1 ]; then
    [ -x third_party/mlx-venv/bin/python ] || [ -x third_party/mlx-venv/bin/python3 ] || return 0
    [ -d models/mlx/Qwen3-1.7B-4bit ] && [ -d models/mlx/Qwen3-TTS-12Hz-0.6B-Base-8bit ] || return 0
    return 1
  fi
  [ -d models/Qwen3-1.7B-int4-ov ] || return 0
  [ -f "$GSV/api_v2.py" ] || return 0
  local f
  for f in "${GSV_REQUIRED[@]}"; do
    [ -s "$GSV/$f" ] || return 0
  done
  [ -x third_party/gsv-venv/bin/python ] || [ -x third_party/gsv-venv/bin/python3 ] || return 0
  return 1
}

if [ "$FIX" = 1 ] && need_fetch; then
  if [ "$BUILD_ONLY" = 1 ]; then
    echo "       -> fetching OpenVINO SDK via deploy/fetch.sh $FETCH_OS --ov-only..."
    ./deploy/fetch.sh "$FETCH_OS" --ov-only || true
  else
    echo "       -> fetching missing models and assets via deploy/fetch.sh $FETCH_OS..."
    ./deploy/fetch.sh "$FETCH_OS" || true
  fi
fi

# OpenVINO SDK (always required)
if [ -d "$OV_ROOT/runtime" ]; then
  ok "OpenVINO SDK ($OV_ROOT)"
else
  fail "OpenVINO SDK missing at $OV_ROOT  ->  ./deploy/fetch.sh $FETCH_OS --ov-only"
fi

# Runtime models & backend assets (skipped under --build-only)
if [ "$BUILD_ONLY" = 0 ]; then
  if [ -s models/wav2lip_gan.xml ] && [ -s models/wav2lip_gan.bin ]; then
    ok "models/wav2lip_gan.{xml,bin}"
  else
    fail "models/wav2lip_gan.{xml,bin} missing  ->  ./deploy/fetch.sh $FETCH_OS"
  fi

  if [ -s models/silero_vad.xml ] && [ -s models/silero_vad.bin ]; then
    ok "models/silero_vad.{xml,bin} (Silero VAD v5)"
  else
    warn "models/silero_vad.{xml,bin} missing (will fall back to energy RMS VAD)  ->  ./deploy/fetch.sh $FETCH_OS"
  fi

  if [ -s models/sensevoice-small-int8-ov/openvino_model.xml ] && [ -s models/sensevoice-small-int8-ov/tokens.txt ]; then
    ok "models/sensevoice-small-int8-ov (SenseVoiceSmall INT8 ASR)"
  elif [ -d models/whisper-small-int8-ov ]; then
    ok "models/whisper-small-int8-ov (Whisper fallback ASR)"
  else
    fail "ASR model missing (SenseVoiceSmall or Whisper)  ->  ./deploy/fetch.sh $FETCH_OS"
  fi

  if [ "$USE_MLX" = 1 ]; then
    if [ -x third_party/mlx-venv/bin/python ] || [ -x third_party/mlx-venv/bin/python3 ]; then
      ok "third_party/mlx-venv (Apple Silicon MLX Metal GPU)"
    else
      fail "third_party/mlx-venv missing  ->  ./deploy/fetch.sh macos"
    fi
    if [ -d models/mlx/Qwen3-1.7B-4bit ] && [ -d models/mlx/Qwen3-TTS-12Hz-0.6B-Base-8bit ]; then
      ok "models/mlx/{Qwen3-1.7B-4bit,Qwen3-TTS-12Hz-0.6B-Base-8bit}"
    else
      warn "models/mlx/* not pre-downloaded (MLX will download from HF on first run)  ->  ./deploy/fetch.sh macos"
    fi
  else
    if [ -d models/Qwen3-1.7B-int4-ov ]; then
      ok "models/Qwen3-1.7B-int4-ov"
    else
      fail "models/Qwen3-1.7B-int4-ov missing  ->  ./deploy/fetch.sh $FETCH_OS"
    fi

    if [ ! -f "$GSV/api_v2.py" ]; then
      fail "$GSV missing  ->  ./deploy/fetch.sh $FETCH_OS"
    else
      MISSING_GSV=0
      for f in "${GSV_REQUIRED[@]}"; do
        if [ ! -s "$GSV/$f" ]; then
          fail "Missing $GSV/$f  ->  ./deploy/fetch.sh $FETCH_OS"
          MISSING_GSV=$((MISSING_GSV + 1))
        fi
      done
      [ "$MISSING_GSV" = 0 ] && ok "third_party/GPT-SoVITS + 7 pretrained files"
    fi

    if [ -x third_party/gsv-venv/bin/python ] || [ -x third_party/gsv-venv/bin/python3 ]; then
      ok "third_party/gsv-venv"
    else
      fail "third_party/gsv-venv missing  ->  ./deploy/fetch.sh $FETCH_OS"
    fi
  fi
fi

if [ "$FAIL" -gt 0 ]; then
  printf 'Prerequisite check failed: %d error(s), %d warning(s). Re-run with --fix or run the commands above.\n' "$FAIL" "$WARN"
  exit 1
fi
[ "$QUIET" = 1 ] || printf 'All required prerequisites satisfied (%d warning(s)).\n' "$WARN"
exit 0
