# Weekday runner (scheduled 2:45pm Arizona = after the US close): refreshes data and the dashboard;
# trades the Alpaca PAPER account only on the last trading day of the month, after the close.
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null
Start-Transcript -Append -Path "logs\run_bot.log" | Out-Null
"==== $(Get-Date -Format s) ===="
$py = "C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe"
& $py fetch_free.py
& $py alpaca_trade.py --only-if-rebalance-day --execute
& $py backtest.py --tranches 4
& $py dashboard.py
& $py paper_status.py
# keep the dashboard web server up (Tailscale HTTPS proxies to it), e.g. after a reboot
if (-not (Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Process -WindowStyle Hidden $py -ArgumentList "-m","http.server","8765","--bind","127.0.0.1","--directory","site"
}
Stop-Transcript | Out-Null
