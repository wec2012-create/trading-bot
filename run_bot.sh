#!/usr/bin/env bash
# Linux equivalent of run_bot.ps1 (systemd timer: weekdays 16:45 New York time).
# Refreshes data + dashboard; trades the Alpaca PAPER account only on the month's last trading day.
cd "$(dirname "$0")"; PY=.venv/bin/python; mkdir -p logs
{
  echo "==== $(date -Is) ===="
  $PY fetch_free.py
  $PY alpaca_trade.py --only-if-rebalance-day --execute
  $PY backtest.py --tranches 4
  $PY dashboard.py
  $PY paper_status.py
} >> logs/run_bot.log 2>&1
