#!/usr/bin/env bash
# One-time server setup (Ubuntu 24.04, run as root). Expects the app unpacked in /opt/trading-bot.
# Re-runnable: safe to run again after a redeploy.
set -euo pipefail
APP=/opt/trading-bot
timedatectl set-timezone America/New_York
# 2 GB swap so pandas/pip are safe on 1 GB machines (e.g. GCP e2-micro)
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  grep -q /swapfile /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -y -qq && apt-get install -y -qq python3-venv curl >/dev/null
id bot &>/dev/null || useradd -r -d "$APP" -s /usr/sbin/nologin bot
python3 -m venv "$APP/.venv"
"$APP/.venv/bin/pip" install -q --upgrade pip
"$APP/.venv/bin/pip" install -q -r "$APP/requirements.txt"
chmod +x "$APP/run_bot.sh"
mkdir -p "$APP/logs" "$APP/site" "$APP/data"
chown -R bot:bot "$APP"
[ -f /etc/trading-bot.env ] || install -m 600 -o bot -g bot /dev/null /etc/trading-bot.env
cp "$APP"/deploy/systemd/* /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now trading-dashboard.service trading-daily.timer trading-status.timer
command -v tailscale >/dev/null || curl -fsSL https://tailscale.com/install.sh | sh
# Firewall: only SSH from anywhere (needed until Tailscale is up); everything else via Tailscale
if command -v ufw >/dev/null; then ufw allow OpenSSH >/dev/null; ufw allow in on tailscale0 >/dev/null; ufw --force enable >/dev/null; fi
echo "setup done"
