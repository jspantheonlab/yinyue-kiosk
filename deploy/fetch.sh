#!/usr/bin/env bash
# Download everything a fresh clone needs to build and package the app (what CI runs before deploy/package.sh):
# the OpenVINO GenAI archive, the models, GPT-SoVITS with its pretrained models, and (linux/macos) its Python venv.
# Skips what is already there. usage: deploy/fetch.sh linux|windows|macos [--ov-only]   (--ov-only: just enough to cargo build)
# Needs: curl, git, unzip, uv (https://docs.astral.sh/uv/; `mise use -g uv`).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v mise >/dev/null 2>&1 && eval "$(mise env -s bash)" || true

OS=${1:?linux|windows|macos}
MODE=${2:-}
case "$OS" in
  linux|macos|windows) ;;
  *) echo "unknown OS $OS (expected: linux|windows|macos)" >&2; exit 1 ;;
esac

# Check required host commands up front before starting multi-GB downloads
check_host_cmds() {
  local missing=0 host_os cmds cmd hint
  host_os="$(uname -s)"
  if [ "$MODE" = --ov-only ]; then
    if [ "$OS" = windows ]; then cmds="curl unzip"; else cmds="curl tar"; fi
  else
    if [ "$OS" = windows ]; then cmds="curl git unzip uv"; else cmds="curl git unzip uv tar"; fi
  fi
  for cmd in $cmds; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      case "$cmd" in
        uv) hint="curl -LsSf https://astral.sh/uv/install.sh | sh  (or: mise use -g uv)" ;;
        *)
          if [ "$host_os" = Darwin ]; then hint="xcode-select --install  (or: brew install $cmd)"
          else hint="sudo apt install -y $cmd"; fi
          ;;
      esac
      echo "missing required command: $cmd  ->  $hint" >&2
      missing=1
    fi
  done
  [ "$missing" = 0 ] || exit 1
}
check_host_cmds

OV_VER=2027.0.0.0.dev20261203
# the converted Wav2Lip/ESRGAN models and copies of the OpenVINO nightly archives (nightlies get deleted upstream)
MIRROR=https://github.com/jspantheonlab/yinyue-kiosk/releases/download/build-inputs
OV_UPSTREAM=https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/$OV_VER
GSV_COMMIT=6d51ffceafbf240145619af4c92408a6e54b7924
GSV=third_party/GPT-SoVITS
PM=$GSV/GPT_SoVITS/pretrained_models
hf() { uvx --from 'huggingface_hub>=0.34' hf download "$@" --quiet; }
get() { # get <file name> <dest>: from the mirror, else upstream
  curl -fL --retry 3 -o "$2" "$MIRROR/$1" || curl -fL --retry 3 -o "$2" "$OV_UPSTREAM/$1"
}

for d in third_party models; do
  if [ -L "$d" ] && [ ! -e "$d" ]; then
    echo "broken symlink: $d -> $(readlink "$d"); remove or fix it first" >&2; exit 1
  fi
  [ -d "$d" ] || mkdir -p "$d"
done

echo "== OpenVINO GenAI $OV_VER"
case $OS in
  linux)   A=openvino_genai_ubuntu24_${OV_VER}_x86_64.tar.gz; D=third_party/ov ;;
  macos)   A=openvino_genai_macos_12_6_${OV_VER}_arm64.tar.gz; D=third_party/ov ;;
  windows) A=openvino_genai_windows_${OV_VER}_x86_64.zip; D=third_party/ov-win ;;
esac
if [ ! -d "$D/runtime" ]; then
  get "$A" "third_party/$A"
  case $A in *.zip) unzip -q "third_party/$A" -d third_party ;; *) tar -xzf "third_party/$A" -C third_party ;; esac
  rm "third_party/$A"
  N=${A%.tar.gz}; ln -sfn "${N%.zip}" "$D"
fi
[ "$MODE" = --ov-only ] && exit 0

echo "== models"
for f in wav2lip_gan.xml wav2lip_gan.bin esrgan_x4.xml esrgan_x4.bin; do
  [ -s "models/$f" ] || curl -fL --retry 3 -o "models/$f" "$MIRROR/$f"
done
# Fast cross-platform ASR (SenseVoiceSmall INT8, ~229 MB, ~8-10x faster than Whisper) + Silero VAD v5 (~659 KB)
if [ ! -s models/sensevoice-small-int8-ov/openvino_model.xml ]; then
  hf apinge/sensevoice-small-int8-asym-ov --local-dir models/sensevoice-small-int8-ov
fi
[ -s models/sensevoice-small-int8-ov/tokens.txt ] || \
  curl -fL --retry 3 -o models/sensevoice-small-int8-ov/tokens.txt \
    https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt
if [ ! -s models/silero_vad.xml ] || [ ! -s models/silero_vad.bin ]; then
  uv run --with openvino python3 tools/convert_silero_vad.py
fi

USE_MLX=0
if [ "$OS" = macos ] && [ "${MACOS_BACKEND:-auto}" != openvino ]; then
  USE_MLX=1
fi

if [ "$USE_MLX" = 1 ]; then
  echo "== Apple Silicon MLX models (Metal GPU LLM + Qwen3-TTS)"
  mkdir -p models/mlx
  [ -d models/mlx/Qwen3-1.7B-4bit ] || hf mlx-community/Qwen3-1.7B-4bit --local-dir models/mlx/Qwen3-1.7B-4bit
  [ -d models/mlx/Qwen3-TTS-12Hz-0.6B-Base-8bit ] || hf mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit --local-dir models/mlx/Qwen3-TTS-12Hz-0.6B-Base-8bit
  rm -rf models/*/.cache models/mlx/*/.cache 2>/dev/null || true

  if [ -L third_party/mlx-venv ] && [ ! -e third_party/mlx-venv ]; then
    echo "broken symlink: third_party/mlx-venv -> $(readlink third_party/mlx-venv); remove or fix it first" >&2; exit 1
  fi
  if [ ! -x third_party/mlx-venv/bin/python ] && [ ! -x third_party/mlx-venv/bin/python3 ]; then
    echo "== Python 3.12 venv for Apple Silicon MLX"
    uv venv -q -p 3.12 --managed-python third_party/mlx-venv
    uv pip install -q --python third_party/mlx-venv/bin/python mlx-lm mlx-audio fastapi uvicorn python-multipart soundfile
  fi
  echo "== done"
  exit 0
fi

[ -d models/Qwen3-1.7B-int4-ov ] || hf OpenVINO/Qwen3-1.7B-int4-ov --revision 6f32d81e9deebeca30bb5490a7176cf4fa8c79e3 --local-dir models/Qwen3-1.7B-int4-ov
[ -d models/whisper-small-int8-ov ] || hf OpenVINO/whisper-small-int8-ov --revision 5b831719e093f86e1970be663e524fe001489f9b --local-dir models/whisper-small-int8-ov
rm -rf models/*/.cache 2>/dev/null || true

echo "== GPT-SoVITS"
if [ -L "$GSV" ] && [ ! -e "$GSV" ]; then
  echo "broken symlink: $GSV -> $(readlink "$GSV"); remove or fix it first" >&2; exit 1
fi
if [ ! -f "$GSV/api_v2.py" ]; then
  git init -q "$GSV"; git -C "$GSV" fetch -q --depth 1 https://github.com/RVC-Boss/GPT-SoVITS "$GSV_COMMIT"; git -C "$GSV" checkout -q FETCH_HEAD
fi
if [ ! -f "$PM/v2Pro/s2Gv2Pro.pth" ] || [ ! -f "$PM/chinese-hubert-base/pytorch_model.bin" ] || \
   [ ! -f "$PM/chinese-roberta-wwm-ext-large/pytorch_model.bin" ] || [ ! -f "$PM/s1v3.ckpt" ] || \
   [ ! -f "$PM/sv/pretrained_eres2netv2w24s4ep4.ckpt" ]; then
  hf lj1995/GPT-SoVITS --revision 8f8857563c040d542de108a2c18b0425abd6c9c5 --local-dir "$PM" \
    --include 'chinese-hubert-base/*' \
    --include 'chinese-roberta-wwm-ext-large/*' \
    --include s1v3.ckpt \
    --include v2Pro/s2Gv2Pro.pth \
    --include sv/pretrained_eres2netv2w24s4ep4.ckpt
fi
rm -rf "$PM/.cache" 2>/dev/null || true
if [ ! -f "$GSV/GPT_SoVITS/text/G2PWModel/g2pW.onnx" ]; then
  curl -fL --retry 3 -o third_party/G2PWModel.zip https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip
  unzip -q third_party/G2PWModel.zip -d "$GSV/GPT_SoVITS/text"; rm third_party/G2PWModel.zip
fi
[ -d "$PM/fast_langdetect" ] || mkdir -p "$PM/fast_langdetect"
[ -s "$PM/fast_langdetect/lid.176.bin" ] || curl -fL --retry 3 -o "$PM/fast_langdetect/lid.176.bin" https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

if [ -L third_party/gsv-venv ] && [ ! -e third_party/gsv-venv ]; then
  echo "broken symlink: third_party/gsv-venv -> $(readlink third_party/gsv-venv); remove or fix it first" >&2; exit 1
fi
if [ "$OS" != windows ] && [ ! -x third_party/gsv-venv/bin/python ] && [ ! -x third_party/gsv-venv/bin/python3 ]; then
  echo "== Python venv for GPT-SoVITS"
  uv venv -q -p 3.10 --managed-python third_party/gsv-venv   # uv's standalone CPython: relocatable, copied into the bundle
  REQ=deploy/gsv-requirements.txt
  if [ "$OS" = macos ]; then sed 's/+cpu//' deploy/gsv-requirements.txt > third_party/gsv-req-macos.txt; REQ=third_party/gsv-req-macos.txt; fi
  uv pip install -q --python third_party/gsv-venv/bin/python --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r "$REQ"
fi
echo "== done"
