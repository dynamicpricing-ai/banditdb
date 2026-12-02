#!/usr/bin/env bash
#
# Generate the key the console's admin dashboard reads /metrics with, in place.
#
#   sudo ./deploy/set-metrics-key.sh          # generate one (refuses to replace)
#   sudo ./deploy/set-metrics-key.sh --show   # print the current one
#
# BANDITDB_METRICS_KEY opens /metrics and no other route, so a leak exposes
# operational series (campaign and arm names, traffic), never campaign data.
#
# Like set-provision-key.sh, the key is generated here and never printed unless
# asked for. Copy it to the console without printing it:
#
#   gcloud compute ssh <vm> --zone=<zone> --tunnel-through-iap \
#     --command='sudo /usr/local/sbin/banditdb-show-metrics-key' \
#     | gcloud secrets versions add BANDITDB_METRICS_KEY --data-file=-
#
# The engine reads it at startup: `sudo systemctl restart banditdb` afterwards.

set -euo pipefail

ENV_FILE=/etc/banditdb/banditdb.env

[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
[ -f "$ENV_FILE" ] || { echo "$ENV_FILE not found — run setup-vm.sh first"; exit 1; }

current() { sed -n 's/^BANDITDB_METRICS_KEY=//p' "$ENV_FILE"; }

if [ "${1:-}" = "--show" ]; then
  KEY="$(current)"
  [ -n "$KEY" ] || { echo "no key set" >&2; exit 1; }
  printf '%s' "$KEY"
  exit 0
fi

if [ -n "$(current)" ]; then
  echo "A metrics key is already set. To rotate it:"
  echo
  echo "    sudo sed -i '/^BANDITDB_METRICS_KEY=/d' $ENV_FILE"
  echo "    sudo ./deploy/set-metrics-key.sh"
  echo "    sudo systemctl restart banditdb"
  echo
  echo "then add the new value as a secret version for the console."
  exit 1
fi

# 48 hex characters: 192 bits, above the engine's 32-character minimum.
KEY="$(openssl rand -hex 24)"
sed -i '/^#\? *BANDITDB_METRICS_KEY=/d' "$ENV_FILE"
printf 'BANDITDB_METRICS_KEY=%s\n' "$KEY" >> "$ENV_FILE"

cat > /usr/local/sbin/banditdb-show-metrics-key <<'EOS'
#!/bin/sh
# No trailing newline: the output is piped straight into Secret Manager.
sed -n 's/^BANDITDB_METRICS_KEY=//p' /etc/banditdb/banditdb.env | tr -d '\n'
EOS
chmod 0700 /usr/local/sbin/banditdb-show-metrics-key

echo "Metrics key generated and written to $ENV_FILE (not shown)."
echo "Restart the engine to load it: sudo systemctl restart banditdb"
