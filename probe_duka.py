import lzma, struct, requests, datetime as dt
for inst in ["DEUIDXEUR", "USA500IDXUSD"]:
    for y, m in [(2026, 11), (2026, 10)]:  # month index in URL is 0-based
        for name in ["BID_candles_hour_1.bi5"]:
            url = f"https://datafeed.dukascopy.com/datafeed/{inst}/{y}/{m:02d}/{name}"
            r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            print("DUKA", inst, y, m, r.status_code, len(r.content))
            if r.ok and r.content:
                raw = lzma.decompress(r.content)
                recs = [struct.unpack(">5if", raw[i:i+24]) for i in range(0, len(raw), 24)]
                print("DUKA rows", len(recs), "first", recs[0], "last", recs[-1])
# daily minute file for a recent day (Dec 4 -> month 11)
url = "https://datafeed.dukascopy.com/datafeed/DEUIDXEUR/2026/11/04/BID_candles_min_1.bi5"
r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
print("DUKA day", r.status_code, len(r.content))
if r.ok and r.content:
    raw = lzma.decompress(r.content)
    recs = [struct.unpack(">5if", raw[i:i+24]) for i in range(0, len(raw), 24)]
    print("DUKA day rows", len(recs), "first", recs[0], "last", recs[-1], "hours", sorted(set(x[0]//3600 for x in recs)))
