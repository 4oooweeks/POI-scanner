import time, pandas as pd, backtest as b, detector as d
t=time.time(); inst,scale=b.INST["EUR_USD"]
blob=b._get(f"{inst}/2023/04/BID_candles_hour_1.bi5"); print("monthly hour file bytes",len(blob),round(time.time()-t,1),"s",flush=True)
t=time.time(); blob=b._get(f"{inst}/2023/04/03/BID_candles_min_1.bi5"); print("daily minute file bytes",len(blob),round(time.time()-t,1),"s",flush=True)
t=time.time(); h1=b.fetch_hourly("EUR_USD",0.5); df=b.to_4h(h1); print("half-year fetch",len(df),"4H candles",round(time.time()-t,1),"s",flush=True)
t=time.time()
for k in range(10): z=d.detect(df.iloc[-500-k:len(df)-k] if k else df.iloc[-500:])
print("detect x10",round(time.time()-t,2),"s; zones",len(z),flush=True)
