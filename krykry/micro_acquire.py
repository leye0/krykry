"""Acquire public spot and USD-M 1m archives; no trading, credentials or paid feeds."""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import numpy as np
from .market import get, archive_url

# Fixed research panel, not a historical top-100 ranking; unavailable pairs reported.
BASES = """BTC ETH SOL BNB XRP ADA DOGE TRX AVAX LINK DOT LTC BCH XLM HBAR SUI TON UNI NEAR AAVE
ATOM ETC FIL ICP ARB OP INJ APT SEI TIA WLD RENDER FET GRT ALGO VET QNT XTZ THETA EGLD
SAND MANA AXS GALA IMX CHZ FLOW ENJ SNX CRV COMP MKR LDO RUNE DYDX GMX PENDLE JUP
PYTH JTO WIF BONK PEPE FLOKI SHIB NOT ENA STRK ZK ZRO ONDO EIGEN TAO KAS STX MINA
ROSE CELO IOTA ZEC DASH ZIL BAT LRC KAVA SUSHI YFI ENS 1INCH MASK ANKR COTI API3
BAND ACH SKL TRB ILV AUDIO FTM NEO""".split()
COLS = ("open","high","low","close","volume","quote_volume","trades","taker_buy_base","taker_buy_quote")
STEP = 60_000


def timestamp_ms(raw):
    t = int(raw)
    return t // 1000 if t >= 10**14 else t


def parse_archive(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError("expected one CSV")
        with z.open(names[0]) as stream:
            for row in csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                if not row or not row[0].isdigit():
                    continue
                if len(row) < 11:
                    raise ValueError("short kline")
                t = timestamp_ms(row[0])
                vals = np.array([float(row[i]) for i in (1,2,3,4,5,7,8,9,10)])
                if (t % STEP or not np.all(np.isfinite(vals)) or min(vals[:4]) <= 0
                        or min(vals[4:]) < 0 or vals[1] < max(vals[0], vals[2], vals[3])
                        or vals[2] > min(vals[0], vals[3])):
                    raise ValueError("invalid kline")
                yield t, vals


def fetch_verified(key):
    raw = get(archive_url(key), missing=True)
    if raw is None:
        return None, None
    checksum = get(archive_url(key + ".CHECKSUM"), missing=True)
    if checksum is None:
        raise ValueError("missing checksum: " + key)
    expected = checksum.decode().split()[0].lower()
    actual = hashlib.sha256(raw).hexdigest()
    if expected != actual:
        raise ValueError("checksum mismatch: " + key)
    return raw, actual


def key_for(market, symbol, period, stamp):
    return f"data/{market}/{period}/klines/{symbol}/1m/{symbol}-1m-{stamp}.zip"


def load_pair(market, symbol, start, end, out):
    n = (end-start).days * 1440
    first = (start-date(1970,1,1)).days * 86_400_000
    values = np.full((n, len(COLS)), np.nan, dtype=np.float64)
    sources, missing = [], []
    def ingest(key):
        raw, sha = fetch_verified(key)
        if raw is None:
            missing.append(key)
            return
        sources.append(dict(key=key, sha256=sha))
        for t, v in parse_archive(raw):
            i = (t-first)//STEP
            if 0 <= i < n:
                if np.isfinite(values[i,0]) and not np.array_equal(values[i],v):
                    raise ValueError("conflicting duplicate timestamp")
                values[i] = v
    days = [start+timedelta(days=i) for i in range((end-start).days)]
    for month in sorted({d.strftime("%Y-%m") for d in days}):
        ingest(key_for(market,symbol,"monthly",month))
    for i, d in enumerate(days):
        if not np.all(np.isfinite(values[i*1440:(i+1)*1440,0])):
            ingest(key_for(market,symbol,"daily",d.isoformat()))
    valid = np.isfinite(values[:,0])
    count = int(valid.sum())
    if count:
        np.savez_compressed(out/(market.replace("/","_")+"-"+symbol+".npz"),
                            first_ms=np.int64(first), step_ms=np.int64(STEP), values=values,
                            columns=np.array(COLS))
    return dict(market=market,symbol=symbol,rows=count,expected=n,coverage=count/n,
                missing_minutes=n-count,sources=sources,missing_archives=missing)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--start", type=date.fromisoformat, required=True)
    p.add_argument("--end", type=date.fromisoformat, required=True, help="exclusive UTC date")
    p.add_argument("--symbols", default=",".join(b+"USDT" for b in BASES))
    p.add_argument("--out", type=Path, default=Path("micro-data"))
    p.add_argument("--workers", type=int, default=12)
    args=p.parse_args()
    syms=list(dict.fromkeys(args.symbols.split(",")))
    if not 0 < (args.end-args.start).days <= 40 or not 1 <= args.workers <= 16:
        p.error("use 1–40 days and 1–16 workers")
    if not syms or any(not re.fullmatch(r"[A-Z0-9]+USDT",s) for s in syms):
        p.error("invalid symbol")
    args.out.mkdir(parents=True,exist_ok=True)
    tasks=[(m,s) for m in ("spot","futures/um") for s in syms]
    def run(pair):
        try:
            r=load_pair(*pair,args.start,args.end,args.out)
        except Exception as e:
            r=dict(market=pair[0],symbol=pair[1],error=str(e),rows=0,coverage=0)
        print(pair,r["rows"],r.get("error",""),flush=True)
        return r
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(run,tasks))
    report=dict(start=args.start.isoformat(),end_exclusive=args.end.isoformat(),
                symbols=syms, selection="fixed candidate panel; not historical ranking",
                total_rows=sum(r["rows"] for r in records), records=records)
    (args.out/"manifest.json").write_text(json.dumps(report,indent=2))
    print("Total rows:",report["total_rows"],flush=True)
    if any(r["coverage"]<.99 for r in records if r["symbol"] in ("BTCUSDT","ETHUSDT")):
        raise SystemExit("core coverage below 99%; inspect manifest")
if __name__=="__main__":
    main()
