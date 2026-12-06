#!/usr/bin/env bash
# Full-screen kiosk on the NUC's display: a single-app Wayland compositor (cage) running Chromium.
# One-time (needs sudo): sudo apt install cage chromium-browser   (or: snap install chromium)
# Run from a TTY autologin (e.g. getty override) or a systemd unit with TTYPath=/dev/tty1.
URL=${1:-http://localhost:8080}
until curl -sf "$URL" >/dev/null; do sleep 1; done   # wait for the server
# E-cores only: P-cores 0-7 are for the voice service (tools/gsv_serve.sh)
exec taskset -c "${KIOSK_CPUS:-8-19}" cage -- \
  chromium-browser --kiosk --noerrdialogs --disable-infobars --no-first-run \
  --autoplay-policy=no-user-gesture-required --use-fake-ui-for-media-stream "$URL"
  # --use-fake-ui-for-media-stream auto-grants the mic prompt so nobody has to tap "Allow" on the kiosk
