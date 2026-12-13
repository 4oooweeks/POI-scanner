# POI Scanner

Finds Otto's HP 4H zones and sends Telegram alerts. It never places trades.

- `detector.py`: the rules. All tunable numbers are at the top.
- `scanner.py`: runs after each 4H close (silent alerts) plus a daily briefing at the 17:00 New York close. Downloads 1H prices from Twelve Data (or OANDA), builds New York-aligned 4H candles, sends new alerts, remembers them in `state.json`.
- `walls.py`: weekly expected-range walls (Dec 13) for the `[fx]` pairs. Alerts add a line with the zone's distance from the weekly open in σ; the daily briefing ends with each pair's 1σ and 90% walls. Gold uses implied vol (Cboe ^GVZ), the FX pairs realised vol (no free FX implied vol).
- `markets.txt`: which markets to scan.
- `run.py`: draw zones on a TradingView CSV to compare with your own markings.
- `test_detector.py`: your approved examples. The hourly job refuses to run if a rule change breaks one.

## Refining the rules while it runs
Change `detector.py` (or a number at its top), add a test for the new example, push.
The next hourly run uses the new rules. Nothing else to restart.

## Secrets (Settings > Secrets and variables > Actions)
`TWELVEDATA_KEY` (or `OANDA_TOKEN`), `TELEGRAM_TOKEN`, optional `TELEGRAM_CHAT_ID`.

## Alert groups
`markets.txt` has three sections, each sent by its own Telegram bot:
`[fx]` uses secret `TELEGRAM_TOKEN`, `[indices]` uses `TELEGRAM_TOKEN_INDICES`, `[crypto]` uses `TELEGRAM_TOKEN_CRYPTO`.
`[side]` (every other FX pair, Dec 10) uses `TELEGRAM_TOKEN_SIDE`, or the main bot with a "Side" prefix until that secret exists. It buzzes your phone, shows only sweep + chain zones, and its daily briefing is one text list.
All bots send to the same `TELEGRAM_CHAT_ID`. A group without its token secret is skipped.
Crypto candles are 4H on UTC (00, 04, 08...), 7 days a week; FX and indices use New York closes.
