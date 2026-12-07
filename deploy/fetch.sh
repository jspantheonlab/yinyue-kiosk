#!/usr/bin/env bash
# Download everything a fresh clone needs to build and package the app (what CI runs before deploy/package.sh):
# the OpenVINO GenAI archive, the models, GPT-SoVITS with its pretrained models, and (linux/macos) its Python venv.
# Skips what is already there. usage: deploy/fetch.sh linux|windows|macos [--ov-only]   (--ov-only: just enough to cargo build)
# Needs: curl, git, unzip, uv (https://docs.astral.sh/uv/; `mise use -g uv`).
set -euo pipefail
cd "$(dirname "$0")/.."
OS=${1:?linux|windows|macos}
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
mkdir -p third_party models

echo "== OpenVINO GenAI $OV_VER"
case $OS in
  linux)   A=openvino_genai_ubuntu24_${OV_VER}_x86_64.tar.gz; D=third_party/ov ;;
  macos)   A=openvino_genai_macos_12_6_${OV_VER}_arm64.tar.gz; D=third_party/ov ;;
  windows) A=openvino_genai_windows_${OV_VER}_x86_64.zip; D=third_party/ov-win ;;
  *) echo "unknown OS $OS"; exit 1 ;;
esac
if [ ! -e "$D" ]; then
  get "$A" "third_party/$A"
  case $A in *.zip) unzip -q "third_party/$A" -d third_party ;; *) tar -xzf "third_party/$A" -C third_party ;; esac
  rm "third_party/$A"
  N=${A%.tar.gz}; ln -s "${N%.zip}" "$D"
fi
[ "${2:-}" = --ov-only ] && exit 0

echo "== models"
for f in wav2lip_gan.xml wav2lip_gan.bin esrgan_x4.xml esrgan_x4.bin; do
  [ -s "models/$f" ] || curl -fL --retry 3 -o "models/$f" "$MIRROR/$f"
done
[ -d models/Qwen3-1.7B-int4-ov ] || hf OpenVINO/Qwen3-1.7B-int4-ov --revision 6f32d81e9deebeca30bb5490a7176cf4fa8c79e3 --local-dir models/Qwen3-1.7B-int4-ov
[ -d models/whisper-small-int8-ov ] || hf OpenVINO/whisper-small-int8-ov --revision 5b831719e093f86e1970be663e524fe001489f9b --local-dir models/whisper-small-int8-ov
rm -rf models/*/.cache

echo "== GPT-SoVITS"
if [ ! -d "$GSV/.git" ]; then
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
rm -rf "$PM/.cache"
if [ ! -f "$GSV/GPT_SoVITS/text/G2PWModel/g2pW.onnx" ]; then
  curl -fL --retry 3 -o third_party/G2PWModel.zip https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip
  unzip -q third_party/G2PWModel.zip -d "$GSV/GPT_SoVITS/text"; rm third_party/G2PWModel.zip
fi
mkdir -p "$PM/fast_langdetect"
[ -s "$PM/fast_langdetect/lid.176.bin" ] || curl -fL --retry 3 -o "$PM/fast_langdetect/lid.176.bin" https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

if [ "$OS" != windows ] && [ ! -x third_party/gsv-venv/bin/python ]; then
  echo "== Python venv for GPT-SoVITS"
  uv venv -q -p 3.10 --managed-python third_party/gsv-venv   # uv's standalone CPython: relocatable, copied into the bundle
  REQ=deploy/gsv-requirements.txt
  if [ "$OS" = macos ]; then sed 's/+cpu//' deploy/gsv-requirements.txt > third_party/gsv-req-macos.txt; REQ=third_party/gsv-req-macos.txt; fi
  uv pip install -q --python third_party/gsv-venv/bin/python --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r "$REQ"
fi
echo "== done"
