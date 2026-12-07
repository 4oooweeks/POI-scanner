import os, requests, yfinance as yf
for s in ["^GDAXI", "DAX=F", "FDAX=F", "FDXM=F", "DY=F", "^GDAXIP", "EXS1.DE", "DAX"]:
    try:
        df = yf.Ticker(s).history(period="30d", interval="1h")
        hrs = sorted(set(df.index.tz_convert("Europe/Berlin").hour)) if len(df) else []
        print(f"DAXPROBE yahoo {s}: {len(df)} rows, last {df.index[-1] if len(df) else None}, close {df['Close'].iloc[-1] if len(df) else None}, berlin hours {hrs}")
    except Exception as e:
        print(f"DAXPROBE yahoo {s}: failed {e}")
for s in ["DAX", "GDAXI", "DE40", "GER40", "DE30/EUR", "GER40/EUR", "DAX/EUR"]:
    j = requests.get("https://api.twelvedata.com/time_series", params={"symbol": s, "interval": "1h", "outputsize": 200, "apikey": os.environ["TWELVEDATA_KEY"], "timezone": "Europe/Berlin"}, timeout=30).json()
    v = j.get("values") or []
    print(f"DAXPROBE td {s}: {j.get('status')} {j.get('message','')[:80]} rows {len(v)} hours {sorted(set(int(x['datetime'][11:13]) for x in v))} meta {j.get('meta',{}).get('type')}")
