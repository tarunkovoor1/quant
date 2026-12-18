#!/usr/bin/env bash
# One-time setup of statastock.com on this Fedora server (192.168.1.98).
# Run from this directory:  ./setup_server.sh   (asks for your sudo password)
set -euo pipefail
cd "$(dirname "$0")"

echo "== Python environment for the chart app"
python3 -m venv /home/ninan/analytics/venv-web
/home/ninan/analytics/venv-web/bin/pip install --upgrade pip
/home/ninan/analytics/venv-web/bin/pip install dash plotly pandas waitress
# SELinux: systemd may only start programs labelled as executables, and files
# under /home are labelled as user files, so label the venv's bin directory
sudo semanage fcontext -a -t bin_t "/home/ninan/analytics/venv-web/bin(/.*)?" 2>/dev/null \
    || sudo semanage fcontext -m -t bin_t "/home/ninan/analytics/venv-web/bin(/.*)?"
sudo restorecon -R /home/ninan/analytics/venv-web/bin

echo "== Caddy web server (automatic HTTPS)"
sudo dnf install -y caddy
sudo cp Caddyfile /etc/caddy/Caddyfile
# SELinux: let Caddy forward to the app on port 8050
sudo setsebool -P httpd_can_network_connect 1

echo "== Firewall: open web ports 80 and 443"
sudo firewall-cmd --permanent --add-service=http --add-service=https
sudo firewall-cmd --reload

echo "== Start the chart app and Caddy now and at every boot"
sudo cp candlechart.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now candlechart
sudo systemctl enable --now caddy

sleep 10   # give the app time to load its data
systemctl --no-pager status candlechart caddy | grep -E "●|Active"
curl -s -o /dev/null -w "Chart app answered locally: HTTP %{http_code}\n" http://127.0.0.1:8050/
curl -sk -o /dev/null -w "Through Caddy: https://192.168.1.98 -> HTTP %{http_code}\n" https://192.168.1.98/

# Copy Caddy's local root certificate somewhere the Mac can fetch it, so the
# browser trusts https://192.168.1.98 without a warning
ROOT=/var/lib/caddy/.local/share/caddy/pki/authorities/local/root.crt
if sudo test -f "$ROOT"; then
    sudo cp "$ROOT" "$PWD/caddy-root.crt"
    sudo chown "$(id -un):" "$PWD/caddy-root.crt"
    echo "Root certificate for your devices: $PWD/caddy-root.crt"
fi
echo "Logs: journalctl -u candlechart -f   and   journalctl -u caddy -f"
