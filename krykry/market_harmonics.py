"""Exploratory cross-sectional spectral atlas of the immutable minute panel."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import signal, ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DAY = 1440
HALF = 15 * DAY

def load(source):
    manifest = json.loads((source / "manifest.json").read_text())
    groups = {"spot": {}, "futures_um": {}, "basis": {}}
    origin = None
    for rec in manifest["records"]:
        if rec["rows"] != 2 * HALF:
            continue
        market = rec["market"].replace("/", "_")
        if market not in ("spot", "futures_um"):
            continue
        symbol = rec["symbol"]
        with np.load(source / f"{market}-{symbol}.npz", allow_pickle=False) as z:
            v = z["values"]
            first, step = int(z["first_ms"]), int(z["step_ms"])
            if origin is None:
                origin = first
            if first != origin or step != 60000 or len(v) != 2 * HALF:
                raise ValueError(f"unaligned {market} {symbol}")
            if list(z["columns"]) != ["open","high","low","close","volume","quote_volume","trades","taker_buy_base","taker_buy_quote"]:
                raise ValueError("unexpected columns")
            if not np.isfinite(v[:, [3, 5, 6]]).all() or (v[:,3] <= 0).any() or (v[:,[5,6]] < 0).any():
                continue
            logp = np.log(v[:,3])
            r = np.diff(logp, prepend=logp[0])
            groups[market][symbol] = dict(returns=r, volatility=np.abs(r), volume=np.log1p(v[:,5]), trades=np.log1p(v[:,6]), logprice=logp)
    for s in sorted(set(groups["spot"]) & set(groups["futures_um"])):
        groups["basis"][s] = {"basis": groups["futures_um"][s]["logprice"] - groups["spot"][s]["logprice"]}
    return groups, origin

def prep(x):
    y = signal.detrend(x, axis=1)
    scale = y.std(axis=1)
    good = scale > 1e-12
    return y[good] / scale[good,None], good

def spectrum(x):
    y, good = prep(x)
    if len(y) < 2:
        raise ValueError("insufficient varying series")
    w = np.hanning(y.shape[1])
    f = np.fft.rfft(y*w, axis=1)
    p = np.abs(f)**2
    p /= np.maximum(p[:,1:].sum(axis=1,keepdims=True), 1e-30)
    return f, p, good

def contrast(p):
    base = ndimage.median_filter(p, size=41, mode="nearest")
    return p / np.maximum(base, 1e-30)

def analyze(x, names, out, key):
    # Exact matched 15-day FFT grids. First half chooses peaks; second tests same bins.
    fa, pa, ga = spectrum(x[:,:HALF])
    fb, pb, gb = spectrum(x[:,HALF:])
    good = ga & gb
    if not good.all():
        x = x[good]; names = np.asarray(names)[good].tolist()
        fa,pa,_ = spectrum(x[:,:HALF]); fb,pb,_ = spectrum(x[:,HALF:])
    a,b = pa.mean(axis=0), pb.mean(axis=0)
    ca,cb = contrast(a), contrast(b)
    bins = np.arange(len(a))
    period = np.divide(HALF, bins, out=np.full(len(a),np.inf), where=bins>0)
    allowed = (period >= 3) & (period <= 3*DAY)
    peaks = signal.find_peaks(ca)[0]
    peaks = peaks[allowed[peaks]]
    peaks = sorted(peaks, key=lambda k: ca[k], reverse=True)[:20]
    # Phase concentration of equal-weight unit phasors across assets.
    def units(f):
        return f / np.maximum(np.abs(f),1e-30)
    ua,ub = units(fa),units(fb)
    rng = np.random.default_rng(20261205)
    # Monte Carlo independent phase null, max across candidate bins.
    # Descriptive: common shocks and asset dependence violate independence.
    null = np.abs(np.exp(1j*rng.uniform(-np.pi,np.pi,(3000,len(x),max(1,len(peaks))))).mean(axis=1)).max(axis=1)
    threshold = float(np.quantile(null,.95))
    rows=[]
    for k in peaks:
        j = max(range(max(1,k-1),min(len(b),k+2)), key=lambda q: cb[q])
        # Phase stability is evaluated at identical bin, not nearest holdout bin.
        u,v=ua[:,k],ub[:,k]
        ph = np.angle(np.conj(u)*v)
        rows.append(dict(period_min=float(period[k]), bin=int(k), discovery_peak_ratio=float(ca[k]),
            holdout_peak_ratio=float(cb[j]), holdout_period_min=float(period[j]),
            discovery_phase_concentration=float(abs(u.mean())),holdout_phase_concentration=float(abs(v.mean())),
            phase_repeat=float(abs(np.exp(1j*ph).mean())),phase_offset_rad=float(np.angle(np.exp(1j*ph).mean())),
            fraction_assets_discovery_peak=float(np.mean(pa[:,k] > 3*ndimage.median_filter(pa[:,max(0,k-20):k+21],size=(1,41),mode="nearest")[:,min(k,20)])),
            asset_phases=[dict(symbol=s, discovery_rad=float(np.angle(i)),holdout_rad=float(np.angle(jj))) for s,i,jj in zip(names,u,v)]))
    # Harmonic candidates only when both peaks recur and frequency bins match integer multiples.
    recurrent=[r for r in rows if r["discovery_peak_ratio"]>=3 and r["holdout_peak_ratio"]>=3]
    harmonics=[]
    for lo in sorted(recurrent,key=lambda r:r["bin"]):
        for hi in recurrent:
            if hi["bin"]<=lo["bin"]: continue
            n=round(hi["bin"]/lo["bin"])
            if 2<=n<=12 and abs(hi["bin"]-n*lo["bin"])<=1:
                harmonics.append(dict(fundamental_min=lo["period_min"],harmonic_min=hi["period_min"],multiple=n))
    fig,ax=plt.subplots(figsize=(11,5))
    ax.loglog(period[allowed],a[allowed],label="Nov 4–18")
    ax.loglog(period[allowed],b[allowed],label="Nov 19–Dec 3",alpha=.8)
    for r in recurrent[:10]:
        ax.axvline(r["period_min"],alpha=.22,linestyle=":")
    ax.set(xlabel="Period (minutes)",ylabel="Mean normalized spectral power",title=key); ax.legend(); fig.tight_layout()
    fig.savefig(out/f"{key}-spectrum.png",dpi=130); plt.close(fig)
    # Mean normalized market signal, spectrogram on rolling 3-day windows.
    y,_=prep(x)
    f,t,p=signal.spectrogram(y.mean(axis=0),fs=1,nperseg=3*DAY,noverlap=2*DAY)
    select=(f>=1/(3*DAY))&(f<=1/3)
    fig,ax=plt.subplots(figsize=(10,5))
    mesh=ax.pcolormesh(t/DAY,1/f[select],10*np.log10(np.maximum(p[select],1e-20)),shading="auto")
    ax.set(yscale="log",xlabel="Days since Nov 4 UTC",ylabel="Period (minutes)",title=key+" / collective spectrogram")
    fig.colorbar(mesh,ax=ax,label="Power (dB)"); fig.tight_layout()
    fig.savefig(out/f"{key}-spectrogram.png",dpi=130); plt.close(fig)
    return dict(assets=len(x),symbols=names,phase_null_95_max=threshold,peaks=rows,harmonic_candidates=harmonics,
                recurrent_count=len(recurrent))

def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    groups,origin=load(source)
    report={"first_ms":origin,"half_minutes":HALF,"method":"Hann FFT, per-asset unit spectral power, discovery/holdout, local median contrast; exploratory not significance of recurrence", "series":{}}
    for market,assets in groups.items():
        names=sorted(assets)
        if not names: continue
        for field in assets[names[0]]:
            if field=="logprice": continue
            key=market+"-"+field
            report["series"][key]=analyze(np.stack([assets[s][field] for s in names]),names,out,key)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    lines=["# Market harmonic atlas","", "Exploratory peaks (local power ratio >=3 in each half, holdout within ±1 FFT bin). No predictive claim.",""]
    for k,v in report["series"].items():
        lines += [f"## {k} — {v['assets']} assets","", "| Period min | Discovery contrast | Holdout contrast | Phase concentration (A/B) |","|---:|---:|---:|---:|"]
        for r in v["peaks"]:
            if r["discovery_peak_ratio"]>=3 and r["holdout_peak_ratio"]>=3:
                lines.append(f"| {r['period_min']:.2f} | {r['discovery_peak_ratio']:.2f} | {r['holdout_peak_ratio']:.2f} | {r['discovery_phase_concentration']:.2f} / {r['holdout_phase_concentration']:.2f} |")
        lines += ["", f"Harmonic candidates: {len(v['harmonic_candidates'])}",""]
    (out/"summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

def self_test():
    rng=np.random.default_rng(1)
    t=np.arange(2*HALF)
    x=np.stack([np.sin(2*np.pi*t/60)+rng.normal(0,.7,len(t)) for _ in range(8)])
    f,p,g=spectrum(x[:,:HALF])
    assert np.argmax(p.mean(axis=0)[1:])+1 == HALF//60
    assert abs((f[:,HALF//60]/abs(f[:,HALF//60])).mean())>.95

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=Path("micro-data"))
    parser.add_argument("--out",type=Path,default=Path("harmonics-results"))
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test: self_test()
    else: run(args.source,args.out)
