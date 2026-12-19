"""Extended analyses for the journal version (Applied Sciences).

E1  Metadata ablation for three drift detectors (SaQC drift-from-norm, peer-trend rule,
    peer-residual level shift), each re-tuned per metadata level on the tuning seasons.
E2  Drift-rate sweep: event recall, detection delay and offset at detection.
E3  Other slow faults: step offset and stuck (flat-lining) probe.
E4  Fewer replicates: 2, 3 and 4 blocks (subsets of the 24-plot trial).
E5  Errors in the stored soil hydraulic parameters (FC, WP).
E6  Data-driven peer groups (hierarchical clustering of the series) instead of design metadata.

Usage:  python bench3.py E1 [seeds...]      (default: tuning seeds, then test seeds)
Results are written next to this file as e<k>_*.csv.
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
import bench as B
import bench2 as B2

HERE = os.path.dirname(os.path.abspath(__file__))
SaQC = B.SaQC
AW_SCALE = 100.0 / 18.0          # 1 % vol. ~ 5.6 points of available water (FC - WP = 18 % vol.)

# ---------------------------------------------------------------- signals and groups
def available_water(p, D, hyd=None):
    hyd = hyd or B.HYD
    out = D.copy()
    tex = p.set_index("plot_id").soil_texture
    for pid in D.columns:
        fc, wp = hyd[tex[pid]]
        out[pid] = 100.0 * (D[pid] - wp) / (fc - wp)
    return out

LEVELS = {  # metadata level -> (group scheme, signal)
    "none": ("all plots (24)", "vwc"),
    "soil only": ("all plots (24)", "aw"),
    "treatment only": ("treatment (8)", "vwc"),
    "soil x treatment": ("soil x treatment (4)", "vwc"),
    "treatment + soil normalisation": ("treatment (8)", "aw"),
}

def groups_for(p, scheme, seed=0):
    return B2.make_groups(p, scheme, np.random.default_rng(seed + 7))

# ---------------------------------------------------------------- detectors on arbitrary groups
def det_dfn(D, groups, spread):
    return B2.saqc_groups(D, groups, spread=spread)

def det_peer(D, groups, s, gate):
    return B2.peer_groups(D, groups, s=s, gate=gate)

def det_shift(D, groups, k, base=21, lag=7):
    """Peer-residual level shift: residual from the peer median compared with its own
    trailing baseline (median of days t-lag-base .. t-lag)."""
    out = pd.DataFrame(False, index=D.index, columns=D.columns)
    for g in groups:
        for pid in g:
            pe = [x for x in g if x != pid]
            if not pe:
                continue
            res = D[pid] - D[pe].median(axis=1)
            bl = res.shift(lag).rolling(base, min_periods=10).median()
            out[pid] = ((res - bl).abs() > k).fillna(False).values
    return out

DETECTORS = {   # parameter grids in the units of each signal (raw VWC, % vol.; available water, %)
    "SaQC DFN": (lambda D, G, q: det_dfn(D, G, q),
                 {"vwc": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0], "aw": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 20.0]}),
    "Peer trend": (lambda D, G, q: det_peer(D, G, q, 0.15),
                   {"vwc": [0.05, 0.1, 0.15, 0.2, 0.3, 0.4], "aw": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]}),
    "Level shift": (lambda D, G, q: det_shift(D, G, q),
                    {"vwc": [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0], "aw": [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 25.0]}),
}

def run_det(name, D, G, q, signal):
    if name == "Peer trend" and signal == "aw":      # gate on the peer median scaled to available water
        return det_peer(D, G, q, 0.15 * AW_SCALE)
    return DETECTORS[name][0](D, G, q)

def season(seed, **kw):
    p, wide = B.load(seed)
    X, sp, dh, ev = B.inject(p, wide, seed, **kw)
    return p, B.daily(X), ev

def signal_of(p, D, sig, hyd=None):
    return available_water(p, D, hyd) if sig == "aw" else D

# ---------------------------------------------------------------- E1
def e1(seeds, params=None):
    rows = []
    for s in seeds:
        p, D, ev = season(s)
        for lev, (sch, sig) in LEVELS.items():
            G = groups_for(p, sch, s); Z = signal_of(p, D, sig)
            for name, (_, grids) in DETECTORS.items():
                for q in ([params[f"{lev}|{name}"]] if params else grids[sig]):
                    fl = run_det(name, Z, G, q, sig)
                    rows.append(dict(seed=s, level=lev, detector=name, param=q, **B.drift_scores(fl, ev, D)))
        print("E1 seed", s, flush=True)
    return pd.DataFrame(rows)

def tune_e1():
    t = e1(B.TUNE)
    t.to_csv(f"{HERE}/e1_tuning.csv", index=False)
    best = t.groupby(["level", "detector", "param"]).day_f1.mean().reset_index().sort_values("day_f1").groupby(["level", "detector"]).tail(1)
    prm = {f"{r.level}|{r.detector}": float(r.param) for r in best.itertuples()}
    json.dump(prm, open(f"{HERE}/e1_params.json", "w"), indent=1)
    return prm

# ---------------------------------------------------------------- configurations used in E2-E6
def configs():
    prm = json.load(open(f"{HERE}/e1_params.json"))
    return {
        "DFN, treatment + soil normalisation": ("SaQC DFN", "treatment (8)", "aw", prm["treatment + soil normalisation|SaQC DFN"]),
        "DFN, soil x treatment": ("SaQC DFN", "soil x treatment (4)", "vwc", prm["soil x treatment|SaQC DFN"]),
        "Peer trend, soil x treatment": ("Peer trend", "soil x treatment (4)", "vwc", prm["soil x treatment|Peer trend"]),
        "Level shift, treatment + soil normalisation": ("Level shift", "treatment (8)", "aw", prm["treatment + soil normalisation|Level shift"]),
        "DFN, no metadata": ("SaQC DFN", "all plots (24)", "vwc", prm["none|SaQC DFN"]),
    }

def run_cfg(cfg, p, D, seed, hyd=None, groups=None):
    det, sch, sig, q = cfg
    G = groups if groups is not None else groups_for(p, sch, seed)
    return run_det(det, signal_of(p, D, sig, hyd), G, q, sig)

# ---------------------------------------------------------------- E2 drift-rate sweep
RATES = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]

def inject_custom(p, wide, seed, kind="drift", rate=None, step=None):
    rng = np.random.default_rng(seed + 9000 + int(1000 * (rate or 0)) + int(10 * (step or 0)))
    X = wide.copy(); events = []
    for pid in rng.choice(X.columns, 3, replace=False):
        start = pd.Timestamp("2024-12-15") + pd.Timedelta(days=int(rng.integers(0, 150)))
        days = int(rng.integers(10, 22)); sign = rng.choice([-1, 1])
        idx = (X.index >= start) & (X.index < start + pd.Timedelta(days=days))
        if kind == "drift":
            X.loc[idx, pid] = X.loc[idx, pid] + sign * rate * (X.index[idx] - start).total_seconds() / 86400
        elif kind == "step":
            X.loc[idx, pid] = X.loc[idx, pid] + sign * step
        elif kind == "stuck":
            ref = X.loc[(X.index < start) & (X.index >= start - pd.Timedelta(hours=24)), pid].median()
            X.loc[idx, pid] = ref + rng.normal(0, 0.05, idx.sum())
        events.append(dict(plot=pid, start=start.normalize(), days=days, slope=sign * (rate or 0)))
    obs = X.notna().values
    m = (rng.random(X.shape) < 0.003) & obs
    pos = rng.random(X.shape) < 0.7
    fac = np.where(pos, rng.uniform(1.25, 1.9, X.shape), rng.uniform(0.45, 0.75, X.shape))
    return X.where(~m, X * fac), events

def e2(seeds):
    C = configs(); rows = []
    for s in seeds:
        p, wide = B.load(s)
        for r in RATES:
            X, ev = inject_custom(p, wide, s, "drift", rate=r); D = B.daily(X)
            for k, c in C.items():
                sc = B.drift_scores(run_cfg(c, p, D, s), ev, D)
                rows.append(dict(seed=s, rate=r, config=k, offset_at_detection=r * sc["delay"] if sc["delay"] == sc["delay"] else np.nan, **sc))
        print("E2 seed", s, flush=True)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- E3 step and stuck faults
def e3(seeds):
    C = configs(); rows = []
    for s in seeds:
        p, wide = B.load(s)
        for kind, kw in [("step 1 % vol.", dict(kind="step", step=1.0)), ("step 2 % vol.", dict(kind="step", step=2.0)),
                         ("step 4 % vol.", dict(kind="step", step=4.0)), ("stuck probe", dict(kind="stuck"))]:
            X, ev = inject_custom(p, wide, s, **kw); D = B.daily(X)
            for k, c in C.items():
                rows.append(dict(seed=s, fault=kind, config=k, **B.drift_scores(run_cfg(c, p, D, s), ev, D)))
        print("E3 seed", s, flush=True)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- E4 replicates
def e4(seeds):
    C = configs(); rows = []
    subsets = {"2 blocks": [1, 3], "3 blocks": [1, 2, 3], "4 blocks": [1, 2, 3, 4]}
    for s in seeds:
        p0, wide0 = B.load(s)
        for lab, blocks in subsets.items():
            p = p0[p0.block.isin(blocks)].reset_index(drop=True)
            wide = wide0[list(p.plot_id)]
            X, sp, dh, ev = B.inject(p, wide, s); D = B.daily(X)
            for k, c in C.items():
                rows.append(dict(seed=s, replicates=lab, n_plots=len(p), config=k, **B.drift_scores(run_cfg(c, p, D, s), ev, D)))
        print("E4 seed", s, flush=True)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- E5 wrong soil parameters
SIGMAS = [0.0, 1.0, 2.0, 3.0, 4.0]

def e5(seeds, reps=3):
    C = configs(); k = "DFN, treatment + soil normalisation"; rows = []
    for s in seeds:
        p, D, ev = season(s)
        for sg in SIGMAS:
            for r in range(reps if sg > 0 else 1):
                rng = np.random.default_rng(s * 100 + r)
                hyd = {t: (fc + rng.normal(0, sg), wp + rng.normal(0, sg)) for t, (fc, wp) in B.HYD.items()}
                sc = B.drift_scores(run_cfg(C[k], p, D, s, hyd=hyd), ev, D)
                rows.append(dict(seed=s, sigma=sg, rep=r, config=k, **sc))
        print("E5 seed", s, flush=True)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- E6 data-driven groups
def cluster_groups(Z, days, k):
    Y = Z.loc[days].interpolate(limit=3).bfill().ffill()
    L = linkage(Y.T.values, method="average", metric="euclidean")
    lab = fcluster(L, k, criterion="maxclust")
    return [list(Z.columns[lab == c]) for c in np.unique(lab)]

def e6(seeds):
    prm = json.load(open(f"{HERE}/e1_params.json")); rows = []
    for s in seeds:
        p, D, ev = season(s)
        early = D.index[(D.index >= "2024-11-22") & (D.index < "2025-03-01")]
        late = D.index[(D.index >= "2025-03-01")]
        for lab, days, k in [("clusters, Nov-Feb data (6)", early, 6), ("clusters, Nov-Feb data (3)", early, 3),
                             ("clusters, whole season (6)", D.index, 6), ("clusters, whole season (3)", D.index, 3),
                             ("clusters, Mar-Jun data (6)", late, 6)]:
            G = cluster_groups(D, days, k)
            fl = run_det("SaQC DFN", D, G, prm["soil x treatment|SaQC DFN"], "vwc")
            sizes = sorted(len(g) for g in G)
            # purity: share of plots whose cluster majority shares their soil x treatment
            key = (p.set_index("plot_id").soil_texture + "|" + p.set_index("plot_id").irrigation_trt)
            pur = np.mean([key[g].value_counts().iloc[0] / len(g) for g in G for _ in g])
            rows.append(dict(seed=s, grouping=lab, sizes=str(sizes), purity=pur, **B.drift_scores(fl, ev, D)))
        print("E6 seed", s, flush=True)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    what = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]] or B.TEST
    if what == "E1tune":
        print(tune_e1())
    elif what == "E1":
        e1(seeds, json.load(open(f"{HERE}/e1_params.json"))).to_csv(f"{HERE}/e1_{seeds[0]}_{seeds[-1]}.csv", index=False)
    else:
        fn = dict(E2=e2, E3=e3, E4=e4, E5=e5, E6=e6)[what]
        fn(seeds).to_csv(f"{HERE}/{what.lower()}_{seeds[0]}_{seeds[-1]}.csv", index=False)
