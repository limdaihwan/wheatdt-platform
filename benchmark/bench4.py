"""Analyses added in revision (journal version).

R1  Strict evaluation (no tolerance zone) and causal (online) flags with detection delay.
R2  Generator sensitivity: probe offsets, plot-level soil heterogeneity, unequal FC-WP between soils,
    larger plot effects.
R3  Small errors (0.25-0.75 % vol.) in the stored soil hydraulic parameters.
R4  Data-driven groups formed on earlier data and evaluated on later data only.
R5  Stuck-value baseline for frozen probes.

Usage: python bench4.py R1|R2|R3|R4|R5   (test seasons 101-120; R5 tunes on seasons 1-5)
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import bench as B, bench2 as B2, bench3 as E

HERE = os.path.dirname(os.path.abspath(__file__))
PRM = json.load(open(os.path.join(HERE, "e1_params.json")))
TP = json.load(open(os.path.join(HERE, "tuned_params.json")))

# ---------------------------------------------------------------- scoring
def score(flag, events, D, strict=False, start=None):
    """Plot-day scores. strict=True: no tolerance zone, an event counts as detected only when its plot is
    flagged on a day inside the event. start: evaluate only days >= start and events that start on or after it."""
    if start is not None:
        events = [e for e in events if e["start"] >= pd.Timestamp(start)]
    ev = pd.DataFrame(False, index=D.index, columns=D.columns)
    slack = pd.DataFrame(False, index=D.index, columns=D.columns)
    for e in events:
        win = (D.index >= e["start"]) & (D.index < e["start"] + pd.Timedelta(days=e["days"]))
        ev.loc[win, e["plot"]] = True
        if not strict:
            sl = (D.index >= e["start"] - pd.Timedelta(days=6)) & (D.index < e["start"] + pd.Timedelta(days=e["days"] + 4))
            slack.loc[sl, e["plot"]] = True
    t0 = max(B.SOW, pd.Timestamp(start)) if start is not None else B.SOW
    valid = np.repeat((D.index >= t0)[:, None], D.shape[1], 1)
    f = flag.values & valid
    tp = (f & ev.values).sum(); fp = (f & ~ev.values & ~slack.values).sum(); fn = (~f & ev.values & valid).sum()
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    det, delays = 0, []
    for e in events:
        end = e["start"] + pd.Timedelta(days=e["days"] + (0 if strict else 3))
        win = (D.index >= e["start"]) & (D.index < end)
        hit = flag.loc[win, e["plot"]]
        if hit.any():
            det += 1; delays.append((hit[hit].index[0] - e["start"]).days)
    fa = 0
    for j, pid in enumerate(D.columns):
        x = (flag[pid].values & valid[:, j] & ~ev[pid].values & ~slack[pid].values).astype(int)
        fa += int((np.diff(np.r_[0, x]) == 1).sum())
    return dict(precision=pr, recall=rc, f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                event_recall=det / len(events) if events else np.nan, false_alarms=fa,
                delay=np.mean(delays) if delays else np.nan, n_events=len(events))

# ---------------------------------------------------------------- causal detectors (use data up to day t only)
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

def _deviants(arr, spread, frac=0.5):
    """Same rule as saqc.funcs.drift.detectDeviants (single linkage, averaged Manhattan distance)."""
    n = arr.shape[1]
    if n <= 1: return []
    d = pdist(arr.T, metric="cityblock") / arr.shape[0]
    cl = fcluster(linkage(d, method="single"), spread, criterion="distance")
    vals, cnt = np.unique(cl, return_counts=True)
    big = vals[cnt > frac * n]
    if len(big) == 0 or cnt.max() == n: return []
    return [i for i, c in enumerate(cl) if c != big[0]]

def dfn_causal(D, groups, spread, w=7):
    """Online drift-from-norm: on each day t the SaQC rule is applied to days t-w+1..t only,
    and only day t is flagged."""
    out = np.zeros(D.shape, bool)
    Di = D.interpolate(limit=3)
    col = {c: k for k, c in enumerate(D.columns)}
    for g in groups:
        if len(g) < 2: continue
        A = Di[g].values
        for t in range(w - 1, len(D)):
            sl = A[t - w + 1:t + 1]
            sl = sl[~np.isnan(sl).any(1)]
            if len(sl) <= 1: continue
            for i in _deviants(sl, spread):
                out[t, col[g[i]]] = True
    return pd.DataFrame(out, index=D.index, columns=D.columns)

def dfn_causal_saqc(D, groups, spread, w=7):
    out = pd.DataFrame(False, index=D.index, columns=D.columns)
    Di = D.interpolate(limit=3)
    for g in groups:
        if len(g) < 2: continue
        cols = [f"f_{c}" for c in g]
        for t in range(w - 1, len(D)):
            sl = Di[g].iloc[t - w + 1:t + 1].copy(); sl.columns = cols
            if sl.isna().all().any(): continue
            qc = B.SaQC(sl).flagDriftFromNorm(cols, window=f"{w}D", spread=spread, frac=0.5)
            for c, cc in zip(g, cols):
                if qc.flags[cc].iloc[-1] > 0: out.iat[t, out.columns.get_loc(c)] = True
    return out

def peer_causal(D, groups, s, gate):
    out = pd.DataFrame(False, index=D.index, columns=D.columns)
    for g in groups:
        for pid in g:
            pe = [x for x in g if x != pid]
            if not pe: continue
            pm = D[pe].median(axis=1); res = D[pid] - pm
            fl = res.rolling(7, min_periods=5).apply(B.trend, raw=True).abs() > s
            fl &= B.slope_series(pm).abs() < gate
            out[pid] = fl.values
    return out

def single_causal(D, s):
    out = pd.DataFrame(False, index=D.index, columns=D.columns)
    for pid in D.columns:
        out[pid] = (D[pid].rolling(7, min_periods=5).apply(B.trend, raw=True).abs() > s).values
    return out

AWS = E.AW_SCALE
CFG = {  # name: (detector, groups, signal, parameter)
    "SaQC DFN, all plots (no design)": ("dfn", "all plots (24)", "vwc", PRM["none|SaQC DFN"]),
    "SaQC DFN, soil x treatment": ("dfn", "soil x treatment (4)", "vwc", PRM["soil x treatment|SaQC DFN"]),
    "SaQC DFN, treatment + AW": ("dfn", "treatment (8)", "aw", PRM["treatment + soil normalisation|SaQC DFN"]),
    "Peer trend, soil x treatment": ("peer", "soil x treatment (4)", "vwc", PRM["soil x treatment|Peer trend"]),
    "Level shift, treatment + AW": ("shift", "treatment (8)", "aw", PRM["treatment + soil normalisation|Level shift"]),
    "Single-series trend": ("single", None, "vwc", TP["drift"]["Single-series trend"]),
}

def run_cfg(name, p, D, seed, causal=False, hyd=None, groups=None):
    det, sch, sig, q = CFG[name]
    Z = E.signal_of(p, D, sig, hyd)
    if det == "single":
        return single_causal(Z, q) if causal else B.dr_self(p, Z, q)
    G = groups if groups is not None else E.groups_for(p, sch, seed)
    gate = 0.15 * (AWS if sig == "aw" else 1.0)
    if det == "dfn":
        return dfn_causal(Z, G, q) if causal else B2.saqc_groups(Z, G, spread=q)
    if det == "peer":
        return peer_causal(Z, G, q, gate) if causal else B2.peer_groups(Z, G, q, gate)
    if det == "shift":
        return E.det_shift(Z, G, q)       # already causal (trailing baseline, no window expansion)

# ---------------------------------------------------------------- R1
def r1(seeds):
    rows = []
    for s in seeds:
        p, D, ev = E.season(s)
        for name in CFG:
            ret = run_cfg(name, p, D, s)
            cau = run_cfg(name, p, D, s, causal=True) if CFG[name][0] in ("dfn", "peer", "single") else ret
            for mode, fl, strict in [("tolerance, retrospective", ret, False), ("strict, retrospective", ret, True),
                                     ("strict, causal", cau, True)]:
                rows.append(dict(seed=s, config=name, mode=mode, **score(fl, ev, D, strict=strict)))
        print("R1 seed", s, flush=True)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- R2
_R = B.BENCH.rstrip("/")  # scenario seasons live next to the baseline: <bench>_soilsd1, <bench>_unequal, ...
SCEN = {
    "baseline": dict(bench=_R),
    "probe offset SD 1% vol.": dict(bench=_R, offset=1.0),
    "probe offset SD 2% vol.": dict(bench=_R, offset=2.0),
    "plot soil FC/WP SD 1% vol.": dict(bench=_R + "_soilsd1"),
    "plot soil FC/WP SD 2% vol.": dict(bench=_R + "_soilsd2"),
    "unequal FC-WP (20 vs 16% vol.)": dict(bench=_R + "_unequal", hyd={"clay loam": (38.0, 18.0), "loam": (28.0, 12.0)}),
    "plot effect SD 10%": dict(bench=_R + "_plotre"),
}
R2_CFG = ["SaQC DFN, all plots (no design)", "SaQC DFN, soil x treatment", "SaQC DFN, treatment + AW",
          "Peer trend, soil x treatment", "Level shift, treatment + AW"]

def r2(seeds):
    rows = []
    base = os.environ.get("WHEATDT_BENCH", B.BENCH)
    for s in seeds:
        for sc, kw in SCEN.items():
            B.BENCH = os.environ.get("WHEATDT_BENCH_" + kw["bench"].split("_")[-1].upper(), kw["bench"]) if kw["bench"] != _R else base
            p, wide = B.load(s)
            if kw.get("offset"):
                rng = np.random.default_rng(s + 4242)
                wide = wide + rng.normal(0, kw["offset"], wide.shape[1])
            X, sp, dh, ev = B.inject(p, wide, s); D = B.daily(X)
            for name in R2_CFG:
                fl = run_cfg(name, p, D, s, hyd=kw.get("hyd"))
                for strict in (False, True):
                    rows.append(dict(seed=s, scenario=sc, config=name, strict=strict, **score(fl, ev, D, strict=strict)))
        B.BENCH = base
        print("R2 seed", s, flush=True)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- R3
def r3(seeds, sigmas=(0.0, 0.25, 0.5, 0.75, 1.0), reps=3):
    rows = []
    for s in seeds:
        p, D, ev = E.season(s)
        for sg in sigmas:
            for r in range(reps if sg > 0 else 1):
                rng = np.random.default_rng(s * 100 + r)
                hyd = {t: (fc + rng.normal(0, sg), wp + rng.normal(0, sg)) for t, (fc, wp) in B.HYD.items()}
                fl = run_cfg("SaQC DFN, treatment + AW", p, D, s, hyd=hyd)
                rows.append(dict(seed=s, sigma=sg, rep=r, **score(fl, ev, D)))
        print("R3 seed", s, flush=True)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- R4
def r4(seeds):
    rows = []; start = "2025-04-01"
    for s in seeds:
        p, D, ev = E.season(s)
        q = PRM["soil x treatment|SaQC DFN"]
        variants = {
            "design metadata (soil x treatment)": E.groups_for(p, "soil x treatment (4)", s),
            "clusters from 1-31 March (6)": E.cluster_groups(D, D.index[(D.index >= "2025-03-01") & (D.index < "2025-04-01")], 6),
            "clusters from 1-31 March (3)": E.cluster_groups(D, D.index[(D.index >= "2025-03-01") & (D.index < "2025-04-01")], 3),
            "clusters from whole season (6), retrospective": E.cluster_groups(D, D.index, 6),
        }
        key = p.set_index("plot_id").soil_texture + "|" + p.set_index("plot_id").irrigation_trt
        for lab, G in variants.items():
            pur = np.mean([key[g].value_counts().iloc[0] / len(g) for g in G for _ in g])
            for mode, fl in [("retrospective", B2.saqc_groups(D, G, spread=q)), ("causal", dfn_causal(D, G, q))]:
                rows.append(dict(seed=s, grouping=lab, mode=mode, purity=pur, **score(fl, ev, D, strict=True, start=start)))
        print("R4 seed", s, flush=True)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- R5 stuck-value baseline
def stuck_flags(X, thr, hours=24):
    sd = X.rolling(hours, min_periods=int(hours * 0.75)).std()
    low = (sd < thr).astype(float)
    return low.resample("D").max().fillna(0).astype(bool)

def r5():
    THR = [0.05, 0.08, 0.1, 0.15, 0.2, 0.25]
    def season_stuck(s):
        p, wide = B.load(s); X, ev = E.inject_custom(p, wide, s, kind="stuck"); return p, X, B.daily(X), ev
    tune = []
    for s in B.TUNE:
        p, X, D, ev = season_stuck(s)
        for t in THR:
            fl = stuck_flags(X, t).reindex(D.index).fillna(False)
            tune.append(dict(thr=t, **score(fl, ev, D)))
    tune = pd.DataFrame(tune); thr = float(tune.groupby("thr").f1.mean().idxmax())
    rows = []
    for s in B.TEST:
        p, X, D, ev = season_stuck(s)
        st = stuck_flags(X, thr).reindex(D.index).fillna(False)
        dfn = run_cfg("SaQC DFN, treatment + AW", p, D, s)
        for lab, fl in [("stuck-value check (24 h SD)", st), ("SaQC DFN, treatment + AW", dfn), ("either", st | dfn)]:
            for strict in (False, True):
                rows.append(dict(seed=s, method=lab, thr=thr, strict=strict, **score(fl, ev, D, strict=strict)))
        print("R5 seed", s, flush=True)
    return pd.DataFrame(rows), thr

# ---------------------------------------------------------------- R6 drift-rate sweep with causal flags
R6_CFG = ["SaQC DFN, treatment + AW", "SaQC DFN, soil x treatment", "Peer trend, soil x treatment",
          "Level shift, treatment + AW", "SaQC DFN, all plots (no design)"]

def r6(seeds):
    rows = []
    for s in seeds:
        p, wide = B.load(s)
        for r in E.RATES:
            X, ev = E.inject_custom(p, wide, s, "drift", rate=r); D = B.daily(X)
            for name in R6_CFG:
                sc = score(run_cfg(name, p, D, s, causal=True), ev, D, strict=True)
                rows.append(dict(seed=s, rate=r, config=name,
                                 offset_at_detection=r * sc["delay"] if sc["delay"] == sc["delay"] else np.nan, **sc))
        print("R6 seed", s, flush=True)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- R7 re-tuned detectors under generator sensitivity scenarios
def _chunks(idx, w=7):
    """Bins of pd.Grouper(freq='7D') as used inside SaQC (origin: midnight of the first timestamp)."""
    t0 = idx[0].normalize()
    return ((idx - t0).days // w).values

def dfn_retro_grid(D, groups, spreads, w=7):
    """Retrospective SaQC drift-from-norm for several spreads at once (same rule as SaQC, fixed 7-day chunks)."""
    outs = {q: np.zeros(D.shape, bool) for q in spreads}
    Di = D.interpolate(limit=3)
    col = {c: k for k, c in enumerate(D.columns)}
    for g in groups:
        if len(g) < 2: continue
        dat = Di[g].dropna()
        if len(dat) < 2: continue
        bins = _chunks(dat.index, w)
        rows = D.index.get_indexer(dat.index)
        A = dat.values
        for b in np.unique(bins):
            m = bins == b
            if m.sum() <= 1: continue
            seg = A[m]
            d = pdist(seg.T, metric="cityblock") / seg.shape[0]
            Z = linkage(d, method="single")
            n = len(g)
            for q in spreads:
                cl = fcluster(Z, q, criterion="distance")
                vals, cnt = np.unique(cl, return_counts=True)
                big = vals[cnt > 0.5 * n]
                if len(big) == 0 or cnt.max() == n: continue
                for i, c in enumerate(cl):
                    if c != big[0]:
                        outs[q][rows[m], col[g[i]]] = True
    return {q: pd.DataFrame(o, index=D.index, columns=D.columns) for q, o in outs.items()}

def peer_stat(D, groups):
    """Residual trend (|r| > 0.85 rule) and peer-median slope for each plot; thresholds applied later."""
    tr = pd.DataFrame(0.0, index=D.index, columns=D.columns); gs = pd.DataFrame(0.0, index=D.index, columns=D.columns)
    for g in groups:
        for pid in g:
            pe = [x for x in g if x != pid]
            if not pe: continue
            pm = D[pe].median(axis=1); res = D[pid] - pm
            tr[pid] = res.rolling(7, min_periods=5).apply(B.trend, raw=True).abs().values
            gs[pid] = B.slope_series(pm).abs().values
    return tr, gs

def shift_stat(D, groups, base=21, lag=7):
    out = pd.DataFrame(0.0, index=D.index, columns=D.columns)
    for g in groups:
        for pid in g:
            pe = [x for x in g if x != pid]
            if not pe: continue
            res = D[pid] - D[pe].median(axis=1)
            bl = res.shift(lag).rolling(base, min_periods=10).median()
            out[pid] = (res - bl).abs().values
    return out

def baseline_corrected(D, groups, base=21, lag=7):
    """Remove each plot's recent offset from its peers (median residual 7-27 days earlier)."""
    out = D.copy()
    for g in groups:
        for pid in g:
            pe = [x for x in g if x != pid]
            if not pe: continue
            res = D[pid] - D[pe].median(axis=1)
            bl = res.shift(lag).rolling(base, min_periods=10).median()
            out[pid] = D[pid] - bl.fillna(res.expanding(min_periods=1).median())
    return out

GRID = {("dfn", "vwc"): [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0],
        ("dfn", "aw"): [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 20.0],
        ("peer", "vwc"): [0.05, 0.1, 0.15, 0.2, 0.3, 0.4], ("peer", "aw"): [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        ("shift", "vwc"): [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0], ("shift", "aw"): [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 25.0],
        ("dfnbc", "vwc"): [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0], ("dfnbc", "aw"): [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0]}
R7_CFG = {  # name: (detector, groups, signal)
    "DFN, no design": ("dfn", "all plots (24)", "vwc"),
    "DFN, soil x treatment": ("dfn", "soil x treatment (4)", "vwc"),
    "DFN, treatment + AW": ("dfn", "treatment (8)", "aw"),
    "Peer trend, no design": ("peer", "all plots (24)", "vwc"),
    "Peer trend, soil x treatment": ("peer", "soil x treatment (4)", "vwc"),
    "Peer trend, treatment + AW": ("peer", "treatment (8)", "aw"),
    "Level shift, no design": ("shift", "all plots (24)", "vwc"),
    "Level shift, soil x treatment": ("shift", "soil x treatment (4)", "vwc"),
    "Level shift, treatment + AW": ("shift", "treatment (8)", "aw"),
    "Offset-corrected DFN, no design": ("dfnbc", "all plots (24)", "vwc"),
    "Offset-corrected DFN, soil x treatment": ("dfnbc", "soil x treatment (4)", "vwc"),
    "Offset-corrected DFN, treatment + AW": ("dfnbc", "treatment (8)", "aw"),
}
R7_SCEN = dict(SCEN)

def r7_season(scen, s):
    kw = R7_SCEN[scen]
    base = os.environ.get("WHEATDT_BENCH", _R)
    B.BENCH = kw["bench"] if kw["bench"] != _R else base
    try:
        p, wide = B.load(s)
    finally:
        B.BENCH = base
    if kw.get("offset"):
        rng = np.random.default_rng(s + 4242)
        wide = wide + rng.normal(0, kw["offset"], wide.shape[1])
    X, sp, dh, ev = B.inject(p, wide, s)
    return p, B.daily(X), ev, kw.get("hyd")

def r7_flags(name, p, D, s, hyd):
    det, sch, sig = R7_CFG[name]
    Z = E.signal_of(p, D, sig, hyd); G = E.groups_for(p, sch, s); grid = GRID[(det, sig)]
    if det == "dfn":
        return dfn_retro_grid(Z, G, grid)
    if det == "dfnbc":
        return dfn_retro_grid(baseline_corrected(Z, G), G, grid)
    if det == "peer":
        tr, gs = peer_stat(Z, G); gate = 0.15 * (AWS if sig == "aw" else 1.0)
        return {q: ((tr > q) & (gs < gate)).apply(B.expand) for q in grid}
    if det == "shift":
        st = shift_stat(Z, G)
        return {q: st > q for q in grid}

def r7(scens):
    rows = []
    for sc in scens:
        for s in B.TUNE + B.TEST:
            p, D, ev, hyd = r7_season(sc, s)
            for name in R7_CFG:
                for q, fl in r7_flags(name, p, D, s, hyd).items():
                    a = score(fl, ev, D); b = score(fl, ev, D, strict=True)
                    rows.append(dict(scenario=sc, seed=s, config=name, param=q, f1=a["f1"], fa=a["false_alarms"],
                                     event_recall=a["event_recall"], f1_strict=b["f1"], fa_strict=b["false_alarms"]))
            print("R7", sc, s, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    what = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]] if what != "R7" else []
    seeds = seeds or B.TEST
    if what == "R7":
        sc = sys.argv[2:]
        r7(sc).to_csv(f"{HERE}/r7_{'_'.join(x.split()[0] for x in sc)}.csv", index=False); sys.exit()
    if what == "R5":
        df, thr = r5(); df.to_csv(f"{HERE}/r5_stuck.csv", index=False); print("threshold", thr)
    else:
        df = dict(R1=r1, R2=r2, R3=r3, R4=r4, R6=r6)[what](seeds)
        df.to_csv(f"{HERE}/{what.lower()}_{seeds[0]}_{seeds[-1]}.csv", index=False)
