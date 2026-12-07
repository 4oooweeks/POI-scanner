"""One-off check: can GitHub reach Yahoo index/futures prices?"""
import yfinance as yf
for s in ["ES=F", "NQ=F", "YM=F", "^GDAXI", "FDAX=F", "^GSPC", "^NDX", "^DJI"]:
    try:
        df = yf.download(s, period="60d", interval="1h", progress=False, auto_adjust=False)
        print(f"YH {s}: {len(df)} rows, last {df.index[-1] if len(df) else None}, hours {sorted(set(df.index.tz_convert('America/New_York').hour)) if len(df) else []}")
    except Exception as e:
        print(f"YH {s}: failed {e}")
