#!/usr/bin/env bash
# Build and package the 100% pure-Rust standalone offline iOS app (`Yinyue.app` + optional `Yinyue-ios.ipa`)
# for iPhone 15 Pro Max and iPhone Duo (Apple Silicon Metal GPU: Wav2Lip + Qwen3-1.7B + Qwen3-TTS + Whisper-tiny).
# Run on macOS with Xcode command-line tools and Rust target `aarch64-apple-ios` (or `aarch64-apple-ios-sim`).
#
# Usage:
#   deploy/package-ios.sh [options]
#
# Options:
#   --target <device|sim>         Target: device (aarch64-apple-ios, default) or sim (aarch64-apple-ios-sim)
#   --release                     Build release profile (default)
#   --debug                       Build debug profile
#   --bundle-id <id>              CFBundleIdentifier (default: com.jspantheonlab.yinyue)
#   --version <ver>               CFBundleShortVersionString (default: 0.1.0)
#   --build-number <num>          CFBundleVersion (default: 1)
#   --deployment-target <ver>     Minimum iOS version (default: 15.0)
#   --embed-all-models            Embed Qwen3 + Qwen3-TTS + Whisper inside Yinyue.app (~3.1 GB .ipa; default embeds Wav2Lip only and downloads rest on first launch)
#   --sign <identity>             codesign identity (e.g. "Apple Development: ...")
#   --provisioning-profile <path> Embed .mobileprovision for device install
#   --entitlements <path>         Entitlements plist (default: ios/Yinyue.entitlements)
#   --no-sign                     Skip codesign (unsigned .app/.ipa for CI or AltStore/Sideloadly)
#   --ipa                         Package dist/Yinyue-ios.ipa (Payload/Yinyue.app)
#   --install-sim                 Install & launch on booted iOS Simulator (sim target only)
#   -h, --help                    Show help
set -euo pipefail
cd "$(dirname "$0")/.."

TARGET_MODE="device"
PROFILE="release"
BUNDLE_ID="com.jspantheonlab.yinyue"
APP_VERSION="0.1.0"
BUILD_NUMBER="1"
DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-15.0}"
EMBED_ALL_MODELS=0
SIGN_IDENTITY=""
PROVISIONING_PROFILE=""
ENTITLEMENTS="ios/Yinyue.entitlements"
NO_SIGN=0
MAKE_IPA=0
INSTALL_SIM=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --target) TARGET_MODE="$2"; shift 2 ;;
    --release) PROFILE="release"; shift ;;
    --debug) PROFILE="debug"; shift ;;
    --bundle-id) BUNDLE_ID="$2"; shift 2 ;;
    --version) APP_VERSION="$2"; shift 2 ;;
    --build-number) BUILD_NUMBER="$2"; shift 2 ;;
    --deployment-target) DEPLOYMENT_TARGET="$2"; shift 2 ;;
    --embed-all-models) EMBED_ALL_MODELS=1; shift ;;
    --sign) SIGN_IDENTITY="$2"; shift 2 ;;
    --provisioning-profile) PROVISIONING_PROFILE="$2"; shift 2 ;;
    --entitlements) ENTITLEMENTS="$2"; shift 2 ;;
    --no-sign) NO_SIGN=1; shift ;;
    --ipa) MAKE_IPA=1; shift ;;
    --install-sim) INSTALL_SIM=1; shift ;;
    -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "package-ios: unknown option: $1" >&2; exit 1 ;;
  esac
done

case "$TARGET_MODE" in
  device) RUST_TARGET="aarch64-apple-ios"; SDK="iphoneos" ;;
  sim)    RUST_TARGET="aarch64-apple-ios-sim"; SDK="iphonesimulator" ;;
  *) echo "package-ios: unknown --target $TARGET_MODE (expected device or sim)" >&2; exit 1 ;;
esac

if [ "$(uname -s)" != Darwin ]; then
  echo "package-ios: must run on macOS with Xcode installed" >&2
  exit 1
fi

if command -v rustup >/dev/null 2>&1; then
  if ! rustup target list --installed | grep -qx "$RUST_TARGET"; then
    echo "== installing Rust target $RUST_TARGET"
    rustup target add "$RUST_TARGET"
  fi
fi

export IPHONEOS_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET"
SDKROOT="$(xcrun --sdk "$SDK" --show-sdk-path)"
export SDKROOT

echo "== building Yinyue for $RUST_TARGET ($PROFILE, iOS $DEPLOYMENT_TARGET)"
CARGO_ARGS=(build --bin avatar --target "$RUST_TARGET")
[ "$PROFILE" = release ] && CARGO_ARGS+=(--release)
cargo "${CARGO_ARGS[@]}"

BIN_PATH="target/$RUST_TARGET/$PROFILE/avatar"
[ -f "$BIN_PATH" ] || { echo "package-ios: missing compiled binary $BIN_PATH" >&2; exit 1; }

OUT_DIR="dist/Yinyue-ios"
APP_DIR="$OUT_DIR/Yinyue.app"
rm -rf "$OUT_DIR"
mkdir -p "$APP_DIR/assets/voice" "$APP_DIR/assets/knowledge" "$APP_DIR/models"

cp "$BIN_PATH" "$APP_DIR/Yinyue"
chmod +x "$APP_DIR/Yinyue"

echo "== bundling avatar, voice reference, knowledge pack & Wav2Lip FP16 safetensors"
cp assets/fox9.json "$APP_DIR/assets/"
cp -R assets/fox9 "$APP_DIR/assets/"
cp assets/voice/ref.wav assets/voice/ref.txt "$APP_DIR/assets/voice/"
cp assets/knowledge/fanren.md "$APP_DIR/assets/knowledge/"

if [ -s models/wav2lip_gan.safetensors ]; then
  cp models/wav2lip_gan.safetensors "$APP_DIR/models/"
else
  echo "package-ios: models/wav2lip_gan.safetensors not found — run ./deploy/fetch.sh ios --w2l-only first" >&2
  exit 1
fi

if [ "$EMBED_ALL_MODELS" -eq 1 ]; then
  echo "== embedding full offline AI models (Qwen3-1.7B + Qwen3-TTS + Whisper-tiny)"
  for f in models/Qwen3-1.7B-Q4_K_M.gguf models/Qwen3-1.7B-tokenizer.json; do
    [ -s "$f" ] || { echo "missing $f (run ./deploy/fetch.sh ios)" >&2; exit 1; }
    cp "$f" "$APP_DIR/models/"
  done
  for d in models/Qwen3-TTS-12Hz-0.6B-Base models/whisper-tiny; do
    [ -d "$d" ] || { echo "missing $d (run ./deploy/fetch.sh ios)" >&2; exit 1; }
    cp -RL "$d" "$APP_DIR/models/"
  done
fi

# Generate iOS AppIcon PNGs from 银月 avatar (zero Python, built-in macOS sips)
ICON_PLIST_FRAGMENT=""
if [ -f assets/fox9/0001.jpg ] && command -v sips >/dev/null 2>&1; then
  TMP_ICON="$(mktemp -d)"
  trap 'rm -rf "$TMP_ICON"' EXIT
  sips -s format png assets/fox9/0001.jpg --out "$TMP_ICON/base.png" >/dev/null
  sips -c 1184 1184 --cropOffset 0 0 "$TMP_ICON/base.png" --out "$TMP_ICON/sq.png" >/dev/null 2>&1 || cp "$TMP_ICON/base.png" "$TMP_ICON/sq.png"
  sips -z 120 120 "$TMP_ICON/sq.png" --out "$APP_DIR/AppIcon60x60@2x.png" >/dev/null
  sips -z 180 180 "$TMP_ICON/sq.png" --out "$APP_DIR/AppIcon60x60@3x.png" >/dev/null
  sips -z 152 152 "$TMP_ICON/sq.png" --out "$APP_DIR/AppIcon76x76@2x~ipad.png" >/dev/null
  sips -z 167 167 "$TMP_ICON/sq.png" --out "$APP_DIR/AppIcon83.5x83.5@2x~ipad.png" >/dev/null
  ICON_PLIST_FRAGMENT='    <key>CFBundleIcons</key>
    <dict>
        <key>CFBundlePrimaryIcon</key>
        <dict>
            <key>CFBundleIconFiles</key>
            <array>
                <string>AppIcon60x60</string>
            </array>
        </dict>
    </dict>
    <key>CFBundleIcons~ipad</key>
    <dict>
        <key>CFBundlePrimaryIcon</key>
        <dict>
            <key>CFBundleIconFiles</key>
            <array>
                <string>AppIcon60x60</string>
                <string>AppIcon76x76</string>
                <string>AppIcon83.5x83.5</string>
            </array>
        </dict>
    </dict>'
fi

cat >"$APP_DIR/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_CN</string>
    <key>CFBundleDisplayName</key>
    <string>銀月</string>
    <key>CFBundleExecutable</key>
    <string>Yinyue</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Yinyue</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${APP_VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${BUILD_NUMBER}</string>
    <key>LSRequiresIPhoneOS</key>
    <true/>
    <key>MinimumOSVersion</key>
    <string>${DEPLOYMENT_TARGET}</string>
    <key>CADisableMinimumFrameDurationOnPhone</key>
    <true/>
    <key>UIApplicationSupportsIndirectInputEvents</key>
    <true/>
    <key>UIRequiresFullScreen</key>
    <false/>
    <key>UIFileSharingEnabled</key>
    <true/>
    <key>LSSupportsOpeningDocumentsInPlace</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>銀月 uses your microphone for push-to-talk and hands-free voice chat. All speech recognition runs 100% on-device.</string>
    <key>UIBackgroundModes</key>
    <array>
        <string>audio</string>
    </array>
    <key>UIApplicationSceneManifest</key>
    <dict>
        <key>UIApplicationSupportsMultipleScenes</key>
        <false/>
        <key>UISceneConfigurations</key>
        <dict>
            <key>UIWindowSceneSessionRoleApplication</key>
            <array>
                <dict>
                    <key>UISceneConfigurationName</key>
                    <string>Default Configuration</string>
                    <key>UISceneDelegateClassName</key>
                    <string>RuneIosSceneDelegate</string>
                </dict>
            </array>
        </dict>
    </dict>
    <key>UIDeviceFamily</key>
    <array>
        <integer>1</integer>
        <integer>2</integer>
    </array>
    <key>UILaunchScreen</key>
    <dict/>
    <key>UIRequiredDeviceCapabilities</key>
    <array>
        <string>arm64</string>
        <string>metal</string>
    </array>
    <key>UISupportedInterfaceOrientations</key>
    <array>
        <string>UIInterfaceOrientationPortrait</string>
        <string>UIInterfaceOrientationLandscapeLeft</string>
        <string>UIInterfaceOrientationLandscapeRight</string>
    </array>
    <key>UISupportedInterfaceOrientations~ipad</key>
    <array>
        <string>UIInterfaceOrientationPortrait</string>
        <string>UIInterfaceOrientationPortraitUpsideDown</string>
        <string>UIInterfaceOrientationLandscapeLeft</string>
        <string>UIInterfaceOrientationLandscapeRight</string>
    </array>
${ICON_PLIST_FRAGMENT}
</dict>
</plist>
EOF

cp ios/PrivacyInfo.xcprivacy "$APP_DIR/PrivacyInfo.xcprivacy"

plutil -lint "$APP_DIR/Info.plist" >/dev/null
plutil -lint "$APP_DIR/PrivacyInfo.xcprivacy" >/dev/null

if [ -n "$PROVISIONING_PROFILE" ]; then
  cp "$PROVISIONING_PROFILE" "$APP_DIR/embedded.mobileprovision"
fi

if [ "$NO_SIGN" -eq 0 ]; then
  if [ -z "$SIGN_IDENTITY" ] && [ "$TARGET_MODE" = sim ]; then
    SIGN_IDENTITY="-"
  fi
  if [ -n "$SIGN_IDENTITY" ]; then
    echo "== codesign ($SIGN_IDENTITY)"
    SIGN_ARGS=(--force --sign "$SIGN_IDENTITY")
    if [ "$TARGET_MODE" = device ] && [ -f "$ENTITLEMENTS" ]; then
      SIGN_ARGS+=(--entitlements "$ENTITLEMENTS")
    fi
    codesign "${SIGN_ARGS[@]}" "$APP_DIR"
  fi
fi

if [ "$MAKE_IPA" -eq 1 ]; then
  echo "== packaging dist/Yinyue-ios.ipa"
  IPA_TMP="$(mktemp -d)"
  mkdir -p "$IPA_TMP/Payload"
  cp -R "$APP_DIR" "$IPA_TMP/Payload/Yinyue.app"
  rm -f dist/Yinyue-ios.ipa
  (cd "$IPA_TMP" && zip -qry "$OLDPWD/dist/Yinyue-ios.ipa" Payload)
  rm -rf "$IPA_TMP"
  ls -lh dist/Yinyue-ios.ipa
fi

if [ "$INSTALL_SIM" -eq 1 ] && [ "$TARGET_MODE" = sim ]; then
  echo "== installing & launching on booted iOS Simulator"
  xcrun simctl install booted "$APP_DIR"
  xcrun simctl launch booted "$BUNDLE_ID"
fi

echo "== done: $APP_DIR ($(du -sh "$APP_DIR" | cut -f1))"
