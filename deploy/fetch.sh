#!/usr/bin/env bash
# Download everything a fresh clone needs to build and package the 100% pure-Rust app (zero Python, zero uv):
# the OpenVINO GenAI archive and the model weights for linux, windows, macos (Apple Silicon), or ios (standalone Metal).
# Skips what is already there. usage: deploy/fetch.sh linux|windows|macos|ios [--ov-only|--w2l-only]
# Needs: curl, tar (linux/macos) or unzip (windows).
set -euo pipefail
cd "$(dirname "$0")/.."

OS=${1:?linux|windows|macos|ios}
MODE=${2:-}
case "$OS" in
  linux|macos|windows|ios) ;;
  *) echo "unknown OS $OS (expected: linux|windows|macos|ios)" >&2; exit 1 ;;
esac

check_host_cmds() {
  local missing=0 host_os cmds cmd hint
  host_os="$(uname -s)"
  if [ "$OS" = windows ]; then cmds="curl unzip"; elif [ "$OS" = ios ]; then cmds="curl"; else cmds="curl tar"; fi
  for cmd in $cmds; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      if [ "$host_os" = Darwin ]; then hint="xcode-select --install  (or: brew install $cmd)"
      else hint="sudo apt install -y $cmd"; fi
      echo "missing required command: $cmd  ->  $hint" >&2
      missing=1
    fi
  done
  [ "$missing" = 0 ] || exit 1
}
check_host_cmds

OV_VER=2027.0.0.0.dev20261203
MIRROR=https://github.com/jspantheonlab/yinyue-kiosk/releases/download/build-inputs
OV_UPSTREAM=https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/$OV_VER

get() {
  curl -fL --retry 3 -sS -o "$2.tmp" "$MIRROR/$1" || curl -fL --retry 3 -sS -o "$2.tmp" "$OV_UPSTREAM/$1"
  mv "$2.tmp" "$2"
}

hf_file() { # hf_file <repo> <rev> <remote_path> <local_dest>
  local repo="$1" rev="$2" file="$3" dest="$4"
  [ -s "$dest" ] && return 0
  mkdir -p "$(dirname "$dest")"
  curl -fL --retry 3 -sS -o "$dest.tmp" "https://huggingface.co/$repo/resolve/$rev/$file"
  mv "$dest.tmp" "$dest"
}

hf_tree() { # hf_tree <repo> <rev> <dest_dir> [subdir]  (pure curl+grep+sed, zero Python)
  local repo="$1" rev="$2" dest="$3" sub="${4:-}"
  local url="https://huggingface.co/api/models/$repo/tree/$rev${sub:+/$sub}"
  local paths
  paths=$(curl -fsSL --retry 3 "$url" \
    | grep -oE '"type":"[a-z]+"|"path":"[^"]+"' | paste - - \
    | grep '^"type":"file"' | sed 's/.*"path":"//;s/"$//')   # LFS entries nest an object, so pair type+path in order
  local f
  for f in $paths; do
    case "$f" in .gitattributes|README.md|LICENSE|*.md) continue ;; esac
    hf_file "$repo" "$rev" "$f" "$dest/$f"
  done
}

for d in third_party models; do
  if [ -L "$d" ] && [ ! -e "$d" ]; then
    echo "broken symlink: $d -> $(readlink "$d"); remove or fix it first" >&2; exit 1
  fi
  [ -d "$d" ] || mkdir -p "$d"
done

if [ "$OS" = ios ]; then
  echo "== iOS standalone Metal models (zero OpenVINO required)"
  [ -s models/wav2lip_gan.safetensors ] || get wav2lip_gan.safetensors models/wav2lip_gan.safetensors
  [ "$MODE" = --w2l-only ] && { echo "== done"; exit 0; }
  hf_file ggml-org/Qwen3-1.7B-GGUF daeb8e2d528a760970442092f6bf1e55c3b659eb Qwen3-1.7B-Q4_K_M.gguf models/Qwen3-1.7B-Q4_K_M.gguf
  hf_file OpenVINO/Qwen3-1.7B-int4-ov 6f32d81e9deebeca30bb5490a7176cf4fa8c79e3 tokenizer.json models/Qwen3-1.7B-tokenizer.json
  if [ ! -s models/Qwen3-TTS-12Hz-0.6B-Base/model.safetensors ] || [ ! -s models/Qwen3-TTS-12Hz-0.6B-Base/speech_tokenizer/model.safetensors ]; then
    hf_tree Qwen/Qwen3-TTS-12Hz-0.6B-Base 5d83992436eae1d760afd27aff78a71d676296fc models/Qwen3-TTS-12Hz-0.6B-Base
    hf_tree Qwen/Qwen3-TTS-12Hz-0.6B-Base 5d83992436eae1d760afd27aff78a71d676296fc models/Qwen3-TTS-12Hz-0.6B-Base speech_tokenizer
  fi
  for f in config.json tokenizer.json model.safetensors; do
    hf_file openai/whisper-tiny main "$f" "models/whisper-tiny/$f"
  done
  echo "== done"
  exit 0
fi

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

echo "== shared OpenVINO models (Wav2Lip, Silero VAD v5, SenseVoiceSmall INT8)"
for f in wav2lip_gan.xml wav2lip_gan.bin; do
  [ -s "models/$f" ] || get "$f" "models/$f"
done
hf_file yangsu0423/silero_vad_op18_ifless_openvino d9d0650cfbc07793c2d0751f0676094c52a6baf6 silero_vad_op18_ifless.xml models/silero_vad.xml
hf_file yangsu0423/silero_vad_op18_ifless_openvino d9d0650cfbc07793c2d0751f0676094c52a6baf6 silero_vad_op18_ifless.bin models/silero_vad.bin
if [ ! -s models/sensevoice-small-int8-ov/openvino_model.xml ]; then
  hf_tree apinge/sensevoice-small-int8-asym-ov main models/sensevoice-small-int8-ov
fi
hf_file csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 main tokens.txt models/sensevoice-small-int8-ov/tokens.txt

if [ "$OS" = macos ] && [ "${MACOS_BACKEND:-auto}" != openvino ]; then
  echo "== Apple Silicon pure-Rust Metal models (Qwen3-1.7B GGUF + Qwen3-TTS-12Hz-0.6B-Base)"
  hf_file ggml-org/Qwen3-1.7B-GGUF daeb8e2d528a760970442092f6bf1e55c3b659eb Qwen3-1.7B-Q4_K_M.gguf models/Qwen3-1.7B-Q4_K_M.gguf
  hf_file OpenVINO/Qwen3-1.7B-int4-ov 6f32d81e9deebeca30bb5490a7176cf4fa8c79e3 tokenizer.json models/Qwen3-1.7B-tokenizer.json
  if [ ! -s models/Qwen3-TTS-12Hz-0.6B-Base/model.safetensors ] || [ ! -s models/Qwen3-TTS-12Hz-0.6B-Base/speech_tokenizer/model.safetensors ]; then
    hf_tree Qwen/Qwen3-TTS-12Hz-0.6B-Base 5d83992436eae1d760afd27aff78a71d676296fc models/Qwen3-TTS-12Hz-0.6B-Base
    hf_tree Qwen/Qwen3-TTS-12Hz-0.6B-Base 5d83992436eae1d760afd27aff78a71d676296fc models/Qwen3-TTS-12Hz-0.6B-Base speech_tokenizer
  fi
  echo "== done"
  exit 0
fi

echo "== OpenVINO GenAI models (ESRGAN, Qwen3-1.7B, Qwen3-TTS-0.6B-Base)"
for f in esrgan_x4.xml esrgan_x4.bin; do
  [ -s "models/$f" ] || get "$f" "models/$f"
done
if [ ! -s models/Qwen3-1.7B-int4-ov/openvino_model.xml ]; then
  hf_tree OpenVINO/Qwen3-1.7B-int4-ov 6f32d81e9deebeca30bb5490a7176cf4fa8c79e3 models/Qwen3-1.7B-int4-ov
fi
if [ ! -s models/Qwen3-TTS-0.6B-Base-ov/openvino_talker_model.xml ]; then
  hf_tree paloik/Qwen3-TTS-12Hz-0.6B-Base-int4-mixed-ov 1298cca1f2e49597ab592dbac935dd8e9f7068c3 models/Qwen3-TTS-0.6B-Base-ov
  hf_tree paloik/Qwen3-TTS-12Hz-0.6B-Base-int4-mixed-ov 1298cca1f2e49597ab592dbac935dd8e9f7068c3 models/Qwen3-TTS-0.6B-Base-ov speech_tokenizer
fi
# Qwen3-TTS shares Qwen3's exact BPE vocabulary: reuse OpenVINO tokenizer IR without any Python conversion
for f in openvino_tokenizer.xml openvino_tokenizer.bin; do
  [ -s "models/Qwen3-TTS-0.6B-Base-ov/$f" ] || cp -L "models/Qwen3-1.7B-int4-ov/$f" "models/Qwen3-TTS-0.6B-Base-ov/$f"
done
echo "== done"
