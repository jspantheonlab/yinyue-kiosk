#!/usr/bin/env bash
# Build the 銀月 desktop app bundle: dist/Yinyue-<os>/ (+ .tar.zst / .zip / .tar.gz) for linux, windows or macos (Apple Silicon).
# The bundle runs the native window (GPUI) with every model in-process, plus the GPT-SoVITS voice service with its own
# Python, started and stopped by the app. Double-click Yinyue(.exe), or run it from a terminal to see the log.
# usage: deploy/package.sh linux|windows|macos [--no-archive]   (inputs: deploy/fetch.sh <os>; macos builds on a Mac)
# Needs (Windows, cross-built here): the MinGW toolchain (x86_64-w64-mingw32-gcc), the Rust x86_64-pc-windows-gnu target,
# and the OpenVINO GenAI Windows archive in third_party/ov-win (same version as third_party/ov).
set -euo pipefail
cd "$(dirname "$0")/.."
OS=${1:?linux|windows|macos}; ARCHIVE=${2:-}
export PATH=$HOME/.cargo/bin:$PATH
command -v mise >/dev/null && eval "$(mise env -s bash)"
OUT=dist/Yinyue-$OS
GSV=third_party/GPT-SoVITS
PY_VER=3.10
rm -rf "$OUT"; mkdir -p "$OUT"/{models,assets/voice,assets/knowledge,gsv}

echo "== app binary"
if [ "$OS" = windows ]; then
  OVW=$(readlink -f third_party/ov-win)
  OPENVINO_SKIP_LINKING=1 OPENVINO_INSTALL_DIR=$OVW cargo build --release --target x86_64-pc-windows-gnu
  cp target/x86_64-pc-windows-gnu/release/avatar.exe "$OUT/Yinyue.exe"
  cp "$OVW"/runtime/bin/intel64/Release/*.dll "$OVW"/runtime/bin/intel64/Release/*.json "$OUT/" 2>/dev/null || true
  for f in "$OVW"/runtime/3rdparty/tbb/bin/*.dll; do [[ $f == *_debug.dll ]] || cp "$f" "$OUT/"; done
  for f in libstdc++-6.dll libgcc_s_seh-1.dll; do cp "$(x86_64-w64-mingw32-gcc -print-file-name=$f)" "$OUT/"; done
  cp /usr/x86_64-w64-mingw32/lib/libwinpthread-1.dll "$OUT/"
else
  KIOSK_BUNDLE=1 cargo build --release --target-dir target/bundle   # RPATH $ORIGIN/lib (macOS: @executable_path/lib) only
  cp target/bundle/release/avatar "$OUT/Yinyue"
  mkdir -p "$OUT/lib"
  if [ "$OS" = macos ]; then
    cp -a third_party/ov/runtime/lib/arm64/Release/. "$OUT/lib/"
    cp -a third_party/ov/runtime/3rdparty/tbb/lib/*.dylib "$OUT/lib/"
  else
    cp -a third_party/ov/runtime/lib/intel64/. "$OUT/lib/"   # found through the binary's $ORIGIN/lib RPATH
    cp -a third_party/ov/runtime/3rdparty/tbb/lib/*.so* "$OUT/lib/"
  fi
fi

echo "== models, avatar, voice, knowledge"
cp models/wav2lip_gan.{xml,bin} models/esrgan_x4.{xml,bin} "$OUT/models/"
cp -r models/Qwen3-1.7B-int4-ov models/whisper-small-int8-ov "$OUT/models/"
cp -r assets/fox7 assets/fox7.json "$OUT/assets/"
cp assets/voice/ref.wav assets/voice/ref.txt "$OUT/assets/voice/"
cp assets/knowledge/fanren.md "$OUT/assets/knowledge/"
if [ "$OS" = macos ]; then DEVICES='# OpenVINO runs on the CPU on a Mac (no Apple GPU / Neural Engine plugin)
LLM_DEVICE=CPU
OV_DEVICE=CPU
ASR_DEVICE=CPU
# the mouth upscaler is too slow for 25 fps on a CPU: off (a slightly softer mouth). SR_MODEL=models/esrgan_x4.xml turns it on
SR_MODEL='
else DEVICES='LLM_DEVICE=GPU
OV_DEVICE=NPU
SR_DEVICE=GPU
ASR_DEVICE=CPU'; fi
cat > "$OUT/kiosk.env" <<EOF
# Settings for the 銀月 app: KEY=VALUE, used unless the environment sets them. Devices: CPU, GPU or NPU.
$DEVICES
# KIOSK=1          full screen (kiosk display)
# PORT=8090        the web page for phones on the LAN (0 = off)
# AVATAR=assets/fox7.json
# KNOWLEDGE=assets/knowledge/fanren.md
# Linux on a hybrid Intel CPU: keep the voice on the P-cores, e.g. TTS_CPUS=0-7
EOF

echo "== voice service (GPT-SoVITS + Python $PY_VER)"
# the code and the pretrained models it uses (not the training data, the zip of G2PW, or unused checkpoints)
rsync -a --exclude .git --exclude '__pycache__' --exclude 'G2PWModel_1.1.zip' --exclude 'gsv-v2final-pretrained' \
  --exclude docs --exclude Docker --exclude '*.ipynb' "$GSV/" "$OUT/gsv/GPT-SoVITS/"
cp deploy/gsv_tts.yaml "$OUT/gsv/tts.yaml"
for f in \
  pretrained_models/chinese-hubert-base/pytorch_model.bin \
  pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin \
  pretrained_models/s1v3.ckpt \
  pretrained_models/v2Pro/s2Gv2Pro.pth \
  pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt \
  pretrained_models/fast_langdetect/lid.176.bin \
  text/G2PWModel/g2pW.onnx; do
  [ -s "$OUT/gsv/GPT-SoVITS/GPT_SoVITS/$f" ] || { echo "missing required GPT-SoVITS file: $f"; exit 1; }
done
if [ "$OS" = windows ]; then
  # python-build-standalone for Windows, packages installed for Windows (wheels only)
  PBS=$(uv python list --all-platforms --show-urls | grep -oE "https://[^ ]*cpython-$PY_VER\.[0-9]+%2B[0-9]+-x86_64-pc-windows-msvc-install_only_stripped\.tar\.gz" | head -1)
  [ -n "$PBS" ] || { echo "no Windows CPython $PY_VER build found"; exit 1; }
  curl -fsSL "$PBS" | tar -xz -C "$OUT/gsv"          # -> gsv/python/python.exe
  # jieba-fast has no Windows wheels (C extension): use the pure-Python jieba behind a jieba_fast shim (same API)
  sed 's/+cpu//' deploy/gsv-requirements.txt | grep -v '^jieba-fast==' > dist/gsv-requirements.txt
  uv pip install --target "$OUT/gsv/python/Lib/site-packages" --python-platform x86_64-pc-windows-msvc --python-version $PY_VER \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    -r dist/gsv-requirements.txt
  mkdir -p "$OUT/gsv/python/Lib/site-packages/jieba_fast"
  printf 'from jieba import *  # shim: GPT-SoVITS imports jieba_fast\nfrom jieba import setLogLevel\n' > "$OUT/gsv/python/Lib/site-packages/jieba_fast/__init__.py"
  printf 'from jieba.posseg import *\n' > "$OUT/gsv/python/Lib/site-packages/jieba_fast/posseg.py"
  # source-only packages are built here: fine for pure Python, but anything with Linux binaries must not ship
  if find "$OUT/gsv/python/Lib/site-packages" -name "*.so*" | grep -q .; then
    echo "Linux-built extension modules in the Windows bundle:"; find "$OUT/gsv/python/Lib/site-packages" -name "*.so*"; exit 1; fi
else
  # the uv-managed standalone CPython the venv was made from (relocatable), plus the venv's packages
  BASE=$(readlink -f third_party/gsv-venv/bin/python); BASE=${BASE%/bin/*}
  cp -a "$BASE" "$OUT/gsv/python"
  cp -a third_party/gsv-venv/lib/python$PY_VER/site-packages/. "$OUT/gsv/python/lib/python$PY_VER/site-packages/"
fi

cat > "$OUT/README.txt" <<'EOF'
銀月 (Yinyue): a talking digital receptionist, all on this PC (OpenVINO on CPU / Intel GPU / NPU).

Start: double-click Yinyue (Linux, macOS) or Yinyue.exe (Windows).
macOS: the app is not signed. After unpacking run once in Terminal: xattr -dr com.apple.quarantine <the Yinyue-macos folder>
(otherwise macOS refuses to open it), then double-click Yinyue; it opens in Terminal, which asks for the microphone. First start takes a minute or two (the voice service and
the models load; the NPU compiles its model once). Type, hold "Hold to talk", or turn on "Hands-free".
Settings: kiosk.env. Logs: the terminal, and logs/voice.log for the voice service.
Phones on the same network can open http://<this PC>:8090/ (set PORT=0 in kiosk.env to turn that off).
Needs: an Intel Core Ultra PC (or any x86-64 PC with OpenVINO-supported CPU/GPU; set the devices to CPU in kiosk.env),
Windows 10/11 or Linux with a Wayland or X11 desktop, or an Apple Silicon Mac (macOS 13+, 16 GB RAM recommended; all on the CPU,
so replies are slower), a microphone and speakers.
EOF

du -sh "$OUT"
if [ "$ARCHIVE" != --no-archive ]; then
  if [ "$OS" = windows ]; then (cd dist && rm -f Yinyue-windows.zip && zip -qr -1 Yinyue-windows.zip Yinyue-windows)
  elif [ "$OS" = macos ]; then tar -C dist -czf dist/Yinyue-macos.tar.gz Yinyue-macos
  else tar -C dist -cf - Yinyue-linux | zstd -q -T0 -3 -o dist/Yinyue-linux.tar.zst -f; fi
  ls -la dist/Yinyue-$OS.*
fi
