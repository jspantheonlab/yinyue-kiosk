#!/usr/bin/env bash
# Monitoring: Grafana LGTM (Loki logs, Grafana, Tempo traces, Mimir/Prometheus metrics + an OTel collector) in one container.
# Published on 127.0.0.1 only: OTLP/HTTP :4318 and Grafana :3000 (login required: user admin, password in
# ~/.config/kiosk/grafana-admin-password). Tailnet access over HTTPS: sudo tailscale serve --bg --https=3000 http://127.0.0.1:3000
# Then: OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 for ./run.sh and tools/host_metrics.py. Stop: docker rm -f kiosk-lgtm
cd "$(dirname "$0")"
docker rm -f kiosk-lgtm >/dev/null 2>&1
exec docker run -d --name kiosk-lgtm --restart unless-stopped --cpuset-cpus "${KIOSK_CPUS:-8-19}" \
  -p 127.0.0.1:3000:3000 -p 127.0.0.1:4318:4318 -v kiosk-lgtm:/data \
  -e GF_AUTH_ANONYMOUS_ENABLED=false \
  -v "$PWD/grafana/kiosk.json:/otel-lgtm/kiosk-dashboard.json:ro" \
  -v "$PWD/grafana/dashboards.yaml:/otel-lgtm/grafana/conf/provisioning/dashboards/kiosk.yaml:ro" \
  grafana/otel-lgtm:0.42.0
