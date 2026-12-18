#!/usr/bin/env bash
# Install deploy/Caddyfile as Caddy's live config and reload Caddy.
# Run:  sudo bash /home/ninan/analytics/dev/trading/deploy/install_caddyfile.sh
set -euo pipefail
SRC="$(dirname "$(readlink -f "$0")")/Caddyfile"
caddy validate --config "$SRC" --adapter caddyfile >/dev/null
install -m 644 -o root -g root "$SRC" /etc/caddy/Caddyfile
restorecon /etc/caddy/Caddyfile 2>/dev/null || true
systemctl reload caddy
if grep -q statastock /etc/caddy/Caddyfile; then
    echo "OK: /etc/caddy/Caddyfile updated and Caddy reloaded"
else
    echo "FAILED: /etc/caddy/Caddyfile was not updated" >&2; exit 1
fi
