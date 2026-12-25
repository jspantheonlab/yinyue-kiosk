#!/usr/bin/env bash
# Build the 銀月 desktop app bundle: dist/Yinyue-<os>/ (+ .tar.zst / .zip / .tar.gz) for linux, windows or macos (Apple Silicon).
# The bundle runs the native window (GPUI) with every model in-process, plus the GPT-SoVITS voice service with its own
# Python, started and stopped by the app. Single-click launch on all 3 platforms (Yinyue.app, Yinyue / .desktop, Yinyue.exe).
# usage: deploy/package.sh linux|windows|macos [--no-archive]   (inputs: deploy/fetch.sh <os>; macos builds on a Mac)
# Needs (Windows, cross-built here): the MinGW toolchain (x86_64-w64-mingw32-gcc), the Rust x86_64-pc-windows-gnu target,
# and the OpenVINO GenAI Windows archive in third_party/ov-win (same version as third_party/ov).
set -euo pipefail
cd "$(dirname "$0")/.."
OS=${1:?linux|windows|macos}; ARCHIVE=${2:-}
case "$OS" in
  linux|windows|macos) ;;
  *) echo "unknown OS $OS (expected: linux|windows|macos)" >&2; exit 1 ;;
esac
export PATH="$HOME/.cargo/bin:$PATH"
command -v mise >/dev/null 2>&1 && eval "$(mise env -s bash)" || true

OUT="dist/Yinyue-$OS"
GSV="third_party/GPT-SoVITS"
PY_VER=3.10
USE_MLX=0
if [ "$OS" = macos ] && [ "${MACOS_BACKEND:-auto}" != openvino ] && \
   { [ -x third_party/mlx-venv/bin/python ] || [ -x third_party/mlx-venv/bin/python3 ]; } && \
   [ -d models/mlx/Qwen3-1.7B-4bit ] && [ -d models/mlx/Qwen3-TTS-12Hz-0.6B-Base-8bit ]; then
  USE_MLX=1
fi
rm -rf "$OUT"

if [ "$OS" = macos ]; then
  APP="$OUT/Yinyue.app"
  MACOS="$APP/Contents/MacOS"
  DATA="$APP/Contents/Resources"
  mkdir -p "$MACOS/lib" "$DATA"/{models,assets/voice,assets/knowledge}
else
  DATA="$OUT"
  mkdir -p "$DATA"/{models,assets/voice,assets/knowledge}
fi

echo "== app binary"
if [ "$OS" = windows ]; then
  OVW=$(readlink -f third_party/ov-win)
  OPENVINO_SKIP_LINKING=1 OPENVINO_INSTALL_DIR="$OVW" cargo build --release --target x86_64-pc-windows-gnu
  cp target/x86_64-pc-windows-gnu/release/avatar.exe "$OUT/Yinyue.exe"
  cp "$OVW"/runtime/bin/intel64/Release/*.dll "$OVW"/runtime/bin/intel64/Release/*.json "$OUT/" 2>/dev/null || true
  for f in "$OVW"/runtime/3rdparty/tbb/bin/*.dll; do [[ $f == *_debug.dll ]] || cp "$f" "$OUT/"; done
  for f in libstdc++-6.dll libgcc_s_seh-1.dll; do cp "$(x86_64-w64-mingw32-gcc -print-file-name=$f)" "$OUT/"; done
  cp /usr/x86_64-w64-mingw32/lib/libwinpthread-1.dll "$OUT/"
elif [ "$OS" = macos ]; then
  KIOSK_BUNDLE=1 cargo build --release --target-dir target/bundle   # RPATH @executable_path/lib only
  cp target/bundle/release/avatar "$MACOS/Yinyue"
  cp -a third_party/ov/runtime/lib/arm64/Release/. "$MACOS/lib/"
  rm -rf "$MACOS/lib/pkgconfig"  # codesign rejects non-Mach-O files inside Contents/MacOS/
  cp -a third_party/ov/runtime/3rdparty/tbb/lib/*.dylib "$MACOS/lib/"
else
  KIOSK_BUNDLE=1 cargo build --release --target-dir target/bundle   # RPATH $ORIGIN/lib only
  cp target/bundle/release/avatar "$OUT/Yinyue"
  mkdir -p "$OUT/lib"
  cp -a third_party/ov/runtime/lib/intel64/. "$OUT/lib/"
  cp -a third_party/ov/runtime/3rdparty/tbb/lib/*.so* "$OUT/lib/"
fi

echo "== models, avatar, voice, knowledge"
cp -L models/wav2lip_gan.{xml,bin} "$DATA/models/"
[ -s models/silero_vad.xml ] && [ -s models/silero_vad.bin ] && cp -L models/silero_vad.{xml,bin} "$DATA/models/"
[ -s models/sensevoice-small-int8-ov/openvino_model.xml ] && cp -RL models/sensevoice-small-int8-ov "$DATA/models/"
if [ "$USE_MLX" = 1 ]; then
  mkdir -p "$DATA/models/mlx"
  cp -RL models/mlx/Qwen3-1.7B-4bit models/mlx/Qwen3-TTS-12Hz-0.6B-Base-8bit "$DATA/models/mlx/"
else
  [ -s models/esrgan_x4.xml ] && [ -s models/esrgan_x4.bin ] && cp -L models/esrgan_x4.{xml,bin} "$DATA/models/"
  cp -RL models/Qwen3-1.7B-int4-ov "$DATA/models/"
  [ -d models/whisper-small-int8-ov ] && cp -RL models/whisper-small-int8-ov "$DATA/models/"
fi
cp -RL assets/fox7 assets/fox7.json "$DATA/assets/"
cp -L assets/voice/ref.wav assets/voice/ref.txt "$DATA/assets/voice/"
cp -L assets/knowledge/fanren.md "$DATA/assets/knowledge/"

if [ "$USE_MLX" = 1 ]; then
  DEVICES='# Apple Silicon Metal GPU (MLX) handles LLM + Qwen3-TTS voice cloning; OpenVINO CPU handles Wav2Lip + SenseVoiceSmall + Silero VAD
BACKEND=mlx
OV_DEVICE=CPU
ASR_DEVICE=CPU
SR_MODEL=
# Optional MLX model overrides (local folder or Hugging Face repo id):
# MLX_LLM_MODEL=models/mlx/Qwen3-1.7B-4bit
# MLX_TTS_MODEL=models/mlx/Qwen3-TTS-12Hz-0.6B-Base-8bit'
elif [ "$OS" = macos ]; then
  DEVICES='# OpenVINO runs on the CPU on a Mac (no Apple GPU / Neural Engine plugin)
BACKEND=openvino
LLM_DEVICE=CPU
OV_DEVICE=CPU
ASR_DEVICE=CPU
# the mouth upscaler is too slow for 25 fps on a CPU: off (a slightly softer mouth). SR_MODEL=models/esrgan_x4.xml turns it on
SR_MODEL='
else
  DEVICES='# AUTO picks Intel NPU / GPU when present and falls back cleanly to CPU
LLM_DEVICE=AUTO
OV_DEVICE=AUTO
SR_DEVICE=AUTO
ASR_DEVICE=CPU'
fi
cat > "$DATA/kiosk.env" <<EOF
# Settings for the 銀月 app: KEY=VALUE, used unless the environment sets them. Devices: AUTO, CPU, GPU or NPU.
$DEVICES
# OV_CACHE_DIR=cache   OpenVINO compiled model cache ("" = off)
# KNOWLEDGE_FULL=1     send full fanren.md every turn (default: smart section selection)
# KIOSK=1              full screen (kiosk display)
# PORT=8090            the web page for phones on the LAN (0 = off)
# AVATAR=assets/fox7.json
# KNOWLEDGE=assets/knowledge/fanren.md
# Linux on a hybrid Intel CPU: keep the voice on the P-cores, e.g. TTS_CPUS=0-7
# macOS OpenVINO fallback: TTS_THREADS defaults automatically to P-core count
EOF

if [ "$USE_MLX" = 1 ]; then
  echo "== Apple Silicon MLX Metal GPU service (Python 3.12)"
  mkdir -p "$DATA/mlx"
  cp -L tools/mlx_serve.py "$DATA/mlx/mlx_serve.py"
  VENV=$(readlink -f third_party/mlx-venv)
  PY_BIN="$VENV/bin/python"; [ -e "$PY_BIN" ] || PY_BIN="$VENV/bin/python3"
  BASE=$(readlink -f "$PY_BIN"); BASE=${BASE%/bin/*}
  MLX_PY_VER=$("$PY_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
  cp -a "$BASE" "$DATA/mlx/python"
  if [ "$VENV" != "$BASE" ] && [ -d "$VENV/lib/python$MLX_PY_VER/site-packages" ]; then
    chmod -R u+w "$DATA/mlx/python/lib/python$MLX_PY_VER/site-packages" 2>/dev/null || true
    cp -a "$VENV/lib/python$MLX_PY_VER/site-packages/." "$DATA/mlx/python/lib/python$MLX_PY_VER/site-packages/"
  fi
  [ -x "$DATA/mlx/python/bin/python3" ] || ln -s python "$DATA/mlx/python/bin/python3"
  find "$DATA/mlx/python" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
else
  echo "== voice service (GPT-SoVITS + Python $PY_VER)"
  mkdir -p "$DATA/gsv"
  # the code and the pretrained models it uses (not the training data, the zip of G2PW, or unused checkpoints)
  rsync -aL --exclude .git --exclude '__pycache__' --exclude 'G2PWModel_1.1.zip' --exclude 'gsv-v2final-pretrained' \
    --exclude docs --exclude Docker --exclude '*.ipynb' "$GSV/" "$DATA/gsv/GPT-SoVITS/"
  cp -L deploy/gsv_tts.yaml "$DATA/gsv/tts.yaml"
  for f in \
    pretrained_models/chinese-hubert-base/pytorch_model.bin \
    pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin \
    pretrained_models/s1v3.ckpt \
    pretrained_models/v2Pro/s2Gv2Pro.pth \
    pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt \
    pretrained_models/fast_langdetect/lid.176.bin \
    text/G2PWModel/g2pW.onnx; do
    [ -s "$DATA/gsv/GPT-SoVITS/GPT_SoVITS/$f" ] || { echo "missing required GPT-SoVITS file: $f" >&2; exit 1; }
  done

  if [ "$OS" = windows ]; then
    # python-build-standalone for Windows, packages installed for Windows (wheels only)
    PBS=$(uv python list --all-platforms --show-urls | grep -oE "https://[^ ]*cpython-$PY_VER\.[0-9]+%2B[0-9]+-x86_64-pc-windows-msvc-install_only_stripped\.tar\.gz" | head -1)
    [ -n "$PBS" ] || { echo "no Windows CPython $PY_VER build found" >&2; exit 1; }
    curl -fsSL "$PBS" | tar -xz -C "$DATA/gsv"          # -> gsv/python/python.exe
    # jieba-fast has no Windows wheels (C extension): use the pure-Python jieba behind a jieba_fast shim (same API)
    sed 's/+cpu//' deploy/gsv-requirements.txt | grep -v '^jieba-fast==' > dist/gsv-requirements.txt
    uv pip install --target "$DATA/gsv/python/Lib/site-packages" --python-platform x86_64-pc-windows-msvc --python-version "$PY_VER" \
      --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
      -r dist/gsv-requirements.txt
    mkdir -p "$DATA/gsv/python/Lib/site-packages/jieba_fast"
    printf 'from jieba import *  # shim: GPT-SoVITS imports jieba_fast\nfrom jieba import setLogLevel\n' > "$DATA/gsv/python/Lib/site-packages/jieba_fast/__init__.py"
    printf 'from jieba.posseg import *\n' > "$DATA/gsv/python/Lib/site-packages/jieba_fast/posseg.py"
    # source-only packages are built here: fine for pure Python, but anything with Linux binaries must not ship
    if find "$DATA/gsv/python/Lib/site-packages" -name "*.so*" | grep -q .; then
      echo "Linux-built extension modules in the Windows bundle:" >&2; find "$DATA/gsv/python/Lib/site-packages" -name "*.so*" >&2; exit 1
    fi
  else
    # Handle both a uv-managed venv (symlinked to standalone CPython) and an already-standalone Python dir (or symlink to one)
    VENV=$(readlink -f third_party/gsv-venv)
    PY_BIN="$VENV/bin/python"; [ -e "$PY_BIN" ] || PY_BIN="$VENV/bin/python3"
    [ -e "$PY_BIN" ] || { echo "missing third_party/gsv-venv/bin/python (run deploy/fetch.sh $OS)" >&2; exit 1; }
    BASE=$(readlink -f "$PY_BIN"); BASE=${BASE%/bin/*}
    cp -a "$BASE" "$DATA/gsv/python"
    if [ "$VENV" != "$BASE" ] && [ -d "$VENV/lib/python$PY_VER/site-packages" ]; then
      chmod -R u+w "$DATA/gsv/python/lib/python$PY_VER/site-packages" 2>/dev/null || true
      cp -a "$VENV/lib/python$PY_VER/site-packages/." "$DATA/gsv/python/lib/python$PY_VER/site-packages/"
    fi
    [ -x "$DATA/gsv/python/bin/python3" ] || ln -s python "$DATA/gsv/python/bin/python3"
  fi
fi

echo "== desktop integration ($OS)"
if [ "$OS" = macos ]; then
  cat > "$APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>Yinyue</string>
  <key>CFBundleDisplayName</key>
  <string>銀月</string>
  <key>CFBundleIdentifier</key>
  <string>com.pantheonlab.yinyue</string>
  <key>CFBundleVersion</key>
  <string>0.3.0</string>
  <key>CFBundleShortVersionString</key>
  <string>0.3.0</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>Yinyue</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSMicrophoneUsageDescription</key>
  <string>銀月 uses the microphone so you can talk to the digital assistant.</string>
</dict>
</plist>
EOF

  # Generate AppIcon.icns from the avatar portrait using macOS built-in sips + iconutil (zero external deps)
  if command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1 && [ -f assets/fox7/0001.jpg ]; then
    ICON_TMP=$(mktemp -d)
    ICONSET="$ICON_TMP/AppIcon.iconset"
    mkdir -p "$ICONSET"
    W=$(sips -g pixelWidth assets/fox7/0001.jpg 2>/dev/null | awk '/pixelWidth/{print $2}')
    H=$(sips -g pixelHeight assets/fox7/0001.jpg 2>/dev/null | awk '/pixelHeight/{print $2}')
    SIDE=$(( W < H ? W : H ))
    OFF_X=$(( (W - SIDE) / 2 ))
    sips -s format png -c "$SIDE" "$SIDE" --cropOffset 0 "$OFF_X" assets/fox7/0001.jpg --out "$ICON_TMP/base.png" >/dev/null
    for sz in 16 32 128 256 512; do
      sips -z "$sz" "$sz" "$ICON_TMP/base.png" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
      sz2=$((sz * 2))
      sips -z "$sz2" "$sz2" "$ICON_TMP/base.png" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null
    done
    iconutil -c icns "$ICONSET" -o "$DATA/AppIcon.icns"
    rm -rf "$ICON_TMP"
  else
    echo "note: skipping AppIcon.icns generation (sips/iconutil unavailable)"
  fi

  # Ad-hoc sign the .app bundle after all resources are in place (OpenVINO/TBB dylibs are already signed by Intel)
  if command -v codesign >/dev/null 2>&1; then
    codesign --force --sign - "$APP"
  fi

  cat > "$OUT/Install-Yinyue.command" <<'EOF'
#!/usr/bin/env bash
# One-click Finder installer for macOS: removes quarantine, copies Yinyue.app to ~/Applications, and opens it.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd -P)"
DEST="$HOME/Applications/Yinyue.app"
echo "Installing 銀月 (Yinyue.app) to $DEST..."
xattr -dr com.apple.quarantine "$DIR" 2>/dev/null || true
mkdir -p "$HOME/Applications"
rm -rf "$DEST"
ditto "$DIR/Yinyue.app" "$DEST"
xattr -dr com.apple.quarantine "$DEST" 2>/dev/null || true
echo "Done! Opening Yinyue.app..."
open "$DEST"
EOF
  chmod +x "$OUT/Install-Yinyue.command"

elif [ "$OS" = linux ]; then
  ICON_FILE=yinyue.png
  if ! "$DATA/gsv/python/bin/python3" -c "
from PIL import Image
im = Image.open('assets/fox7/0001.jpg')
s = min(im.size); x = (im.width - s) // 2
im.crop((x, 0, x + s, s)).resize((256, 256), Image.LANCZOS).save('$OUT/yinyue.png')
" 2>/dev/null; then
    cp -L assets/fox7/0001.jpg "$OUT/yinyue.jpg"
    ICON_FILE=yinyue.jpg
  fi
  cat > "$OUT/Yinyue.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=銀月 (Yinyue)
Comment=Local digital human assistant
Exec=./Yinyue
Icon=$ICON_FILE
Terminal=false
Categories=Utility;AudioVideo;
EOF
  cat > "$OUT/install-desktop.sh" <<EOF
#!/usr/bin/env bash
# Register 銀月 (Yinyue) in ~/.local/share/applications/yinyue.desktop for single-click desktop menu launch.
set -euo pipefail
DIR="\$(cd "\$(dirname "\$0")" && pwd -P)"
APPS="\$HOME/.local/share/applications"
mkdir -p "\$APPS"
cat > "\$APPS/yinyue.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=銀月 (Yinyue)
Comment=Local digital human assistant
Exec="\$DIR/Yinyue"
Path=\$DIR
Icon=\$DIR/$ICON_FILE
Terminal=false
Categories=Utility;AudioVideo;
DESK
chmod +x "\$APPS/yinyue.desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "\$APPS" 2>/dev/null || true
echo "Installed desktop shortcut: \$APPS/yinyue.desktop"
EOF
  chmod +x "$OUT/install-desktop.sh"

elif [ "$OS" = windows ]; then
  cat > "$OUT/Install-Shortcut.ps1" <<'EOF'
# Create Desktop and Start Menu shortcuts for Yinyue.exe.
$ErrorActionPreference = 'Stop'
$Dir = $PSScriptRoot
$Exe = Join-Path $Dir 'Yinyue.exe'
if (-not (Test-Path $Exe)) { Write-Error "Yinyue.exe not found in $Dir"; exit 1 }
$Shell = New-Object -ComObject WScript.Shell
$Targets = @(
    (Join-Path ([Environment]::GetFolderPath('Desktop')) 'Yinyue.lnk'),
    (Join-Path ([Environment]::GetFolderPath('Programs')) 'Yinyue.lnk')
)
foreach ($Lnk in $Targets) {
    $Sc = $Shell.CreateShortcut($Lnk)
    $Sc.TargetPath = $Exe
    $Sc.WorkingDirectory = $Dir
    $Sc.IconLocation = "$Exe,0"
    $Sc.Description = 'Yinyue local digital assistant'
    $Sc.Save()
    Write-Host "Created shortcut: $Lnk"
}
EOF
fi

cat > "$OUT/README.txt" <<'EOF'
銀月 (Yinyue): a talking digital assistant running 100% locally.
  - macOS (Apple Silicon): MLX Metal GPU (Qwen3-1.7B + Qwen3-TTS voice clone) + OpenVINO CPU (Wav2Lip, SenseVoiceSmall ASR, Silero VAD v5).
  - Linux & Windows: OpenVINO (CPU / Intel GPU / NPU: Qwen3-1.7B, SenseVoiceSmall ASR, Silero VAD v5, Wav2Lip) + GPT-SoVITS voice.

Single-click launch:
  - macOS (Apple Silicon, macOS 13+):
      Double-click Install-Yinyue.command (clears quarantine, installs Yinyue.app to ~/Applications, and opens it),
      OR run once in Terminal: xattr -dr com.apple.quarantine <this folder>  and double-click Yinyue.app.
      macOS will ask for microphone permission on first voice use.
  - Linux (x86-64, Wayland/X11 + Vulkan):
      Double-click Yinyue, or run ./install-desktop.sh to add 銀月 to your desktop application menu.
  - Windows (x86-64, Windows 10/11):
      Double-click Yinyue.exe (opens directly with no console window), or right-click Install-Shortcut.ps1 ->
      "Run with PowerShell" to add Desktop and Start Menu shortcuts.

Startup check (CLI):
  - Linux:   ./Yinyue check
  - macOS:   ./Yinyue.app/Contents/MacOS/Yinyue check
  - Windows: .\Yinyue.exe check

First start opens the window immediately while models and the voice service load in the background. OpenVINO caches
compiled models in cache/ (OV_CACHE_DIR) so subsequent starts are much faster. On Linux and Windows, devices default
to AUTO (uses Intel NPU/GPU when available and falls back cleanly to CPU).

Settings: kiosk.env (inside Yinyue.app/Contents/Resources/kiosk.env on macOS).
Logs & cache: logs/{app,voice}.log and cache/ next to the binary on Linux/Windows; macOS Yinyue.app stores logs and cache in ~/Library/Application Support/Yinyue (keeps the app bundle sealed and preserves cache across upgrades).
Web UI:   phones on the same LAN can open http://<this PC>:8090/ (set PORT=0 in kiosk.env to disable).
EOF

du -sh "$OUT"
if [ "$ARCHIVE" != --no-archive ]; then
  if [ "$OS" = windows ]; then (cd dist && rm -f Yinyue-windows.zip && zip -qr -1 Yinyue-windows.zip Yinyue-windows)
  elif [ "$OS" = macos ]; then tar -C dist -czf dist/Yinyue-macos.tar.gz Yinyue-macos
  else tar -C dist -cf - Yinyue-linux | zstd -q -T0 -3 -o dist/Yinyue-linux.tar.zst -f; fi
  ls -la dist/Yinyue-$OS.*
fi
