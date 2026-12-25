#!/usr/bin/env bash
# Build the 100% pure-Rust 銀月 desktop app bundle (zero Python): dist/Yinyue-<os>/ (+ archive) for linux, windows or macos.
# Single native binary (GPUI) running all models in-process (Rust Metal GPU + OpenVINO on macOS; OpenVINO GenAI on Linux/Windows).
# usage: deploy/package.sh linux|windows|macos [--no-archive]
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
USE_METAL=0
if [ "$OS" = macos ] && [ "${MACOS_BACKEND:-auto}" != openvino ] && \
   [ -s models/Qwen3-1.7B-Q4_K_M.gguf ] && [ -s models/Qwen3-1.7B-tokenizer.json ] && \
   [ -s models/Qwen3-TTS-12Hz-0.6B-Base/model.safetensors ]; then
  USE_METAL=1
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
if [ "$USE_METAL" = 1 ]; then
  cp -L models/Qwen3-1.7B-Q4_K_M.gguf models/Qwen3-1.7B-tokenizer.json "$DATA/models/"
  cp -RL models/Qwen3-TTS-12Hz-0.6B-Base "$DATA/models/"
else
  [ -s models/esrgan_x4.xml ] && [ -s models/esrgan_x4.bin ] && cp -L models/esrgan_x4.{xml,bin} "$DATA/models/"
  cp -RL models/Qwen3-1.7B-int4-ov "$DATA/models/"
  [ -d models/Qwen3-TTS-0.6B-Base-ov ] && cp -RL models/Qwen3-TTS-0.6B-Base-ov "$DATA/models/"
  [ -d models/whisper-small-int8-ov ] && [ ! -s models/sensevoice-small-int8-ov/openvino_model.xml ] && cp -RL models/whisper-small-int8-ov "$DATA/models/"
fi
cp -RL assets/fox7 assets/fox7.json "$DATA/assets/"
cp -L assets/voice/ref.wav assets/voice/ref.txt "$DATA/assets/voice/"
cp -L assets/knowledge/fanren.md "$DATA/assets/knowledge/"

if [ "$USE_METAL" = 1 ]; then
  DEVICES='# 100% pure-Rust in-process Metal GPU (Qwen3-1.7B GGUF + Qwen3-TTS-0.6B-Base) + OpenVINO CPU (Wav2Lip + SenseVoiceSmall + Silero VAD)
BACKEND=metal
OV_DEVICE=CPU
ASR_DEVICE=CPU
SR_MODEL='
elif [ "$OS" = macos ]; then
  DEVICES='# OpenVINO CPU fallback on macOS
BACKEND=openvino
LLM_DEVICE=CPU
OV_DEVICE=CPU
ASR_DEVICE=CPU
TTS_DEVICE=CPU
SR_MODEL='
else
  DEVICES='# AUTO picks Intel NPU / GPU when present and falls back cleanly to CPU
LLM_DEVICE=AUTO
OV_DEVICE=AUTO
SR_DEVICE=AUTO
ASR_DEVICE=CPU
TTS_DEVICE=CPU'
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
EOF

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
  <string>0.4.0</string>
  <key>CFBundleShortVersionString</key>
  <string>0.4.0</string>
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
  fi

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
  cp -L assets/fox7/0001.jpg "$OUT/yinyue.jpg"
  ICON_FILE=yinyue.jpg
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
銀月 (Yinyue): a 100% pure-Rust, zero-Python talking digital assistant running completely locally.
  - macOS (Apple Silicon): in-process Rust Metal GPU (Qwen3-1.7B + Qwen3-TTS voice clone) + OpenVINO CPU (Wav2Lip, SenseVoiceSmall ASR, Silero VAD v5).
  - Linux & Windows: in-process OpenVINO GenAI (CPU / Intel GPU / NPU: Qwen3-1.7B, Qwen3-TTS voice clone, SenseVoiceSmall ASR, Silero VAD v5, Wav2Lip).

Single-click launch:
  - macOS (Apple Silicon, macOS 13+):
      Double-click Install-Yinyue.command (clears quarantine, installs Yinyue.app to ~/Applications, and opens it),
      OR run once in Terminal: xattr -dr com.apple.quarantine <this folder>  and double-click Yinyue.app.
  - Linux (x86-64, Wayland/X11 + Vulkan):
      Double-click Yinyue, or run ./install-desktop.sh to add 銀月 to your desktop application menu.
  - Windows (x86-64, Windows 10/11):
      Double-click Yinyue.exe (console-less), or right-click Install-Shortcut.ps1 -> "Run with PowerShell".

Startup check (CLI):
  - Linux:   ./Yinyue check
  - macOS:   ./Yinyue.app/Contents/MacOS/Yinyue check
  - Windows: .\Yinyue.exe check

Settings: kiosk.env (inside Yinyue.app/Contents/Resources/kiosk.env on macOS).
Logs & cache: logs/app.log and cache/ next to the binary on Linux/Windows; macOS Yinyue.app uses ~/Library/Application Support/Yinyue.
Web UI:   phones on the same LAN can open http://<this PC>:8090/ (set PORT=0 in kiosk.env to disable).
EOF

du -sh "$OUT"
if [ "$ARCHIVE" != --no-archive ]; then
  if [ "$OS" = windows ]; then (cd dist && rm -f Yinyue-windows.zip && zip -qr -1 Yinyue-windows.zip Yinyue-windows)
  elif [ "$OS" = macos ]; then tar -C dist -czf dist/Yinyue-macos.tar.gz Yinyue-macos
  else tar -C dist -cf - Yinyue-linux | zstd -q -T0 -3 -o dist/Yinyue-linux.tar.zst -f; fi
  ls -la dist/Yinyue-$OS.*
fi
