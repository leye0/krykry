"""Build 5-second daily shards from verified public spot 1s / USD-M aggTrades."""
import argparse
import io
import json
import hashlib
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date,timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from .micro_acquire import fetch_verified

STEP=5000
N=17280
PANEL="BTC ETH SOL BNB XRP ADA DOGE AVAX LINK DOT LTC BCH XLM HBAR SUI UNI NEAR AAVE ATOM TRX".split()
COLS=("open","high","low","close","base_volume","quote_volume","count","taker_buy_base","taker_buy_quote")
VERSION="5s-v1"

def day_ms(d):
    return (d-date(1970,1,1)).days*86400000

def empty():
    x=np.zeros((N,9),np.float64);x[:,:4]=np.nan
    return x

def ts_ms(x):
    a=np.asarray(x,dtype=np.int64)
    return np.where(a>=10**14,a//1000,a)

def merge(x,idx,ohlc,totals):
    """Ordered rows within chunk, with groups potentially spanning chunks."""
    if not len(idx):return
    if np.any(np.diff(idx)<0) or idx[0]<0 or idx[-1]>=N:
        raise ValueError("unordered or outside UTC day")
    starts=np.r_[0,np.flatnonzero(np.diff(idx))+1];ends=np.r_[starts[1:]-1,len(idx)-1];g=idx[starts]
    unset=np.isnan(x[g,0])
    x[g[unset],0]=ohlc[starts[unset],0]
    x[g,1]=np.fmax(x[g,1],np.maximum.reduceat(ohlc[:,1],starts))
    x[g,2]=np.fmin(x[g,2],np.minimum.reduceat(ohlc[:,2],starts))
    x[g,3]=ohlc[ends,3]
    x[g,4:]+=np.add.reduceat(totals,starts,axis=0)

def frames(raw,cols):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[n for n in z.namelist() if n.endswith(".csv")]
        if len(names)!=1:raise ValueError("expected one CSV")
        with z.open(names[0]) as f:
            line=f.readline().decode("utf-8-sig")
        header=0 if not line.split(",")[0].strip().isdigit() else None
        with z.open(names[0]) as f:
            for frame in pd.read_csv(f,header=header,usecols=cols,chunksize=250000):
                yield frame.to_numpy()

def spot(raw,first):
    x=empty();seen=np.zeros(86400,bool)
    for a in frames(raw,[0,1,2,3,4,5,7,8,9,10]):
        t=ts_ms(a[:,0]);seconds=(t-first)//1000
        if np.any((t-first)%1000) or np.any(seconds<0) or np.any(seconds>=86400) or np.any(np.diff(seconds)<=0) or seen[seconds].any():
            raise ValueError("invalid/duplicate spot second")
        seen[seconds]=True
        v=a[:,1:].astype(float)
        if not np.isfinite(v).all() or np.any(v[:,:4]<=0) or np.any(v[:,4:]<0):
            raise ValueError("invalid spot values")
        active=v[:,4]>0
        merge(x,seconds[active]//5,v[active,:4],v[active,4:])
    if not seen.all():raise ValueError("spot archive lacks seconds")
    return x,dict(input_rows=int(seen.sum()),count_kind="raw_trade_count")

def futures(raw,first):
    x=empty();last_id=None;last_t=None;rows=0
    for a in frames(raw,[0,1,2,3,4,5,6]):
        ids=a[:,0].astype(np.int64);t=ts_ms(a[:,5]);p=a[:,1].astype(float);q=a[:,2].astype(float)
        if not len(ids):continue
        if (last_id is not None and ids[0]<=last_id) or np.any(np.diff(ids)<=0):
            raise ValueError("unordered or duplicate aggregate IDs")
        if (last_t is not None and t[0]<last_t) or np.any(np.diff(t)<0):
            raise ValueError("unordered aggregate times")
        if not np.isfinite(p).all() or not np.isfinite(q).all() or np.any(p<=0) or np.any(q<=0):
            raise ValueError("invalid trade")
        maker=np.array([str(v).lower() for v in a[:,6]])
        if not np.isin(maker,["true","false","0","1"]).all():raise ValueError("invalid maker field")
        buy=np.isin(maker,["false","0"]);quote=p*q
        merge(x,(t-first)//STEP,np.column_stack((p,p,p,p)),
              np.column_stack((q,quote,np.ones(len(p)),q*buy,quote*buy)))
        last_id=ids[-1];last_t=t[-1];rows+=len(ids)
    if not rows:raise ValueError("empty aggregate archive")
    return x,dict(input_rows=rows,count_kind="aggregate_trade_count")

def reconcile(x,minute):
    a=x.reshape(1440,12,9);vol=a[:,:,5].sum(axis=1);m=minute[:,5]
    active=a[:,:,4]>0;has=active.any(axis=1);ref=np.isfinite(m)&(m>0)
    # Only actual traded candles are compared; no fabricated prices on empty bins.
    first=np.argmax(active,axis=1);last=11-np.argmax(active[:,::-1],axis=1);i=np.arange(1440)
    with np.errstate(invalid="ignore"):
        hi=np.max(np.where(active,a[:,:,1],-np.inf),axis=1)
        lo=np.min(np.where(active,a[:,:,2],np.inf),axis=1)
    ohlc=np.column_stack((a[i,first,0],hi,lo,a[i,last,3]))
    ok=has&ref
    match=np.all(np.isclose(ohlc[ok],minute[ok,:4],rtol=1e-7,atol=1e-12),axis=1)
    error=np.abs(ohlc[ok]/minute[ok,:4]-1)*10000
    worst=error.max(axis=1) if len(error) else np.array([])
    volerr=np.abs(vol-m)/np.where(ref,m,1)
    return dict(minute_volume_ratio=float(vol.sum()/m[ref].sum()) if ref.any() else None,
        price_field_exact_fraction=np.isclose(ohlc[ok],minute[ok,:4],rtol=1e-7,atol=1e-12).mean(axis=0).tolist() if len(error) else [],
        price_error_p99_bps=float(np.quantile(worst,.99)) if len(worst) else None,
        price_error_max_bps=float(worst.max()) if len(worst) else None,
        within_1bp_fraction=float((worst<=1).mean()) if len(worst) else None,
        minute_volume_error_p99_fraction=float(np.quantile(volerr[ref],.99)) if ref.any() else None,
        matched_active_minutes=int(ok.sum()),reference_active_minutes=int(ref.sum()),
        ohlc_match_fraction=float(match.mean()) if len(match) else None)

def quality_ok(market,c):
    if c["minute_volume_ratio"] is None or not .995<=c["minute_volume_ratio"]<=1.005:
        return False
    if c["reference_active_minutes"]==0 or c["matched_active_minutes"]!=c["reference_active_minutes"]:
        return False
    if c["minute_volume_error_p99_fraction"] is None or c["minute_volume_error_p99_fraction"]>.01:
        return False
    if market=="spot":
        return c["ohlc_match_fraction"] is not None and c["ohlc_match_fraction"]>=.99
    return (c["within_1bp_fraction"] is not None and c["within_1bp_fraction"]>=.99
            and c["price_error_max_bps"] is not None and c["price_error_max_bps"]<=5.)

def acquire(task,root,ref):
    market,s,d=task;first=day_ms(d);stamp=d.isoformat()
    key=(f"data/spot/daily/klines/{s}/1s/{s}-1s-{stamp}.zip" if market=="spot"
         else f"data/futures/um/daily/aggTrades/{s}/{s}-aggTrades-{stamp}.zip")
    raw,sha=fetch_verified(key)
    if raw is None:raise ValueError("archive missing "+key)
    x,stats=(spot if market=="spot" else futures)(raw,first)
    source=ref/((market.replace("/","_"))+"-"+s+".npz")
    with np.load(source,allow_pickle=False) as z:
        offset=(first-int(z["first_ms"]))//60000
        if offset<0 or offset+1440>len(z["values"]):raise ValueError("reference day outside range")
        minute=z["values"][offset:offset+1440]
    check=reconcile(x,minute)
    # Distinguish exact match from small price deviations; use a strict
    # economic-error gate for aggregate trades. Never overwrite source OHLC.
    if not quality_ok(market,check):
        raise ValueError("minute reconciliation failed "+json.dumps(check))
    dest=root/market.replace("/","_")/s/(stamp+".npz");dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,values=x,first_ms=np.int64(first),step_ms=np.int64(STEP),columns=np.array(COLS),
                        count_kind=np.array(stats["count_kind"]),version=np.array(VERSION))
    meta=dict(market=market,symbol=s,date=stamp,archive=key,archive_sha256=sha,archive_bytes=len(raw),
      path=str(dest.relative_to(root)),bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
      grid_rows=N,traded_rows=int(np.count_nonzero(x[:,4])),**stats,**check)
    print(json.dumps(meta),flush=True);return meta

def main():
    p=argparse.ArgumentParser();p.add_argument("--start",type=date.fromisoformat,required=True)
    p.add_argument("--end",type=date.fromisoformat,required=True);p.add_argument("--symbols",default=",".join(s+"USDT" for s in PANEL))
    p.add_argument("--out",type=Path,default=Path("micro-5s"));p.add_argument("--reference",type=Path,default=Path("micro-data"))
    p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    syms=list(dict.fromkeys(a.symbols.split(",")))
    if not 0<(a.end-a.start).days<=30 or not 1<=a.workers<=8 or not all(re.fullmatch("[A-Z0-9]+USDT",s) for s in syms):p.error("invalid range, workers or symbol")
    tasks=[(m,s,a.start+timedelta(days=i)) for i in range((a.end-a.start).days) for s in syms for m in ("spot","futures/um")]
    a.out.mkdir(parents=True,exist_ok=True)
    def run(t):
        try:return acquire(t,a.out,a.reference)
        except Exception as e:
            r=dict(market=t[0],symbol=t[1],date=t[2].isoformat(),error=str(e));print(json.dumps(r),flush=True);return r
    with ThreadPoolExecutor(max_workers=a.workers) as pool:records=list(pool.map(run,tasks))
    good=[r for r in records if "error" not in r]
    meta=dict(version=VERSION,start=a.start.isoformat(),end_exclusive=a.end.isoformat(),symbols=syms,
      records=records,expected=len(tasks),complete=len(good),grid_rows=sum(r["grid_rows"] for r in good),
      traded_rows=sum(r["traded_rows"] for r in good),archive_bytes=sum(r["archive_bytes"] for r in good),
      compressed_bytes=sum(r["bytes"] for r in good))
    (a.out/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("Summary",json.dumps({k:v for k,v in meta.items() if k!="records"}),flush=True)
    if len(good)!=len(tasks):raise SystemExit("incomplete acquisition; inspect logs")
if __name__=="__main__":main()
