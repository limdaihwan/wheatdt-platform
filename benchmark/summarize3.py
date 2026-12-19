"""Summary statistics for the journal version: season means, bootstrap 95% CIs and
paired Wilcoxon signed-rank tests with Holm correction. Writes summary3.json."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: pd.read_csv(os.path.join(HERE, f))
rng = np.random.default_rng(0)

def ci(v, n=10000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) == 0: return [np.nan, np.nan]
    b = rng.choice(v, (n, len(v))).mean(1)
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]

def ms(v):
    v = np.asarray(v, float)
    return dict(mean=round(float(np.nanmean(v)), 3), sd=round(float(np.nanstd(v, ddof=1)), 3), ci=ci(v))

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

tests = []
def paired(label, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b, zero_method="zsplit").pvalue)
    tests.append(dict(test=label, mean_a=round(float(a.mean()), 3), mean_b=round(float(b.mean()), 3), p=p))

out = {}
# ---- conference benchmark (unchanged code and seeds)
t = rd("test_results_rerun.csv")
out["spike"] = {m: dict(precision=round(g.precision.mean(), 3), recall=round(g.recall.mean(), 3), f1=ms(g.f1))
                for m, g in t[t.task == "spike"].groupby("method")}
out["drift"] = {m: dict(precision=round(g.day_precision.mean(), 3), recall=round(g.day_recall.mean(), 3), f1=ms(g.day_f1),
                        fa=ms(g.false_alarms), event_recall=round(g.event_recall.mean(), 3), delay=round(g.delay.mean(), 2))
                for m, g in t[t.task == "drift"].groupby("method")}
piv = t[t.task == "spike"].pivot(index="seed", columns="method", values="f1")
paired("spike: Proposed vs SaQC", piv["Proposed"], piv["SaQC (range + offset)"])
paired("spike: Proposed vs Hampel", piv["Proposed"], piv["Hampel filter"])
pd_ = t[t.task == "drift"].pivot(index="seed", columns="method", values="day_f1")
paired("drift: SaQC DFN (soil x trt) vs peer trend", pd_["SaQC drift-from-norm"], pd_["Proposed"])

# ---- E1 metadata x detector
e1 = rd("e1_101_120.csv")
out["e1"] = {f"{l}|{d}": dict(f1=ms(g.day_f1), fa=ms(g.false_alarms), event_recall=round(g.event_recall.mean(), 3),
                              precision=round(g.day_precision.mean(), 3), recall=round(g.day_recall.mean(), 3))
             for (l, d), g in e1.groupby(["level", "detector"])}
out["e1_params"] = json.load(open(os.path.join(HERE, "e1_params.json")))
w = e1.pivot_table(index="seed", columns=["detector", "level"], values="day_f1")
for d in ["SaQC DFN", "Peer trend", "Level shift"]:
    paired(f"E1 {d}: trt+norm vs none", w[(d, "treatment + soil normalisation")], w[(d, "none")])
    paired(f"E1 {d}: soil x trt vs none", w[(d, "soil x treatment")], w[(d, "none")])
paired("E1 trt+norm: DFN vs peer trend", w[("SaQC DFN", "treatment + soil normalisation")], w[("Peer trend", "treatment + soil normalisation")])
paired("E1 trt+norm: DFN vs level shift", w[("SaQC DFN", "treatment + soil normalisation")], w[("Level shift", "treatment + soil normalisation")])
paired("E1 DFN: trt+norm vs soil x trt", w[("SaQC DFN", "treatment + soil normalisation")], w[("SaQC DFN", "soil x treatment")])
# range of algorithm effect vs metadata effect at each level
best_by_level = e1.groupby(["level", "detector"]).day_f1.mean().unstack()
out["e1_range_over_detectors"] = {l: round(float(r.max() - r.min()), 3) for l, r in best_by_level.iterrows()}
out["e1_range_over_levels"] = {d: round(float(c.max() - c.min()), 3) for d, c in best_by_level.items()}

# ---- grouping and robustness (conference analyses)
g = rd("grouping_results.csv"); gn = rd("grouping_normalized.csv"); rob = rd("robustness_results.csv"); rn = rd("rob_normalized_trt8.csv")
out["grouping_peer"] = {s: ms(x.day_f1) for s, x in g[g.method == "Peer trend + gate"].groupby("scheme")}
out["grouping_dfn_raw"] = {s: ms(x.day_f1) for s, x in g[g.method == "SaQC DFN"].groupby("scheme")}
out["grouping_dfn_norm"] = {s: ms(x.day_f1) for s, x in gn.groupby("scheme")}
out["rob_drift"] = {f"{s}|{m}": ms(x.day_f1) for (s, m), x in rob[rob.task == "drift"].groupby(["scenario", "method"])}
out["rob_drift_fa"] = {f"{s}|{m}": round(float(x.false_alarms.mean()), 2) for (s, m), x in rob[rob.task == "drift"].groupby(["scenario", "method"])}
out["rob_spike"] = {f"{s}|{m}": ms(x.f1) for (s, m), x in rob[rob.task == "spike"].groupby(["scenario", "method"])}
out["rob_norm"] = {s: ms(x.day_f1) for s, x in rn.groupby("scenario")}

# ---- E2 drift rate
e2 = rd("e2_101_120.csv")
out["e2"] = {f"{c}|{r}": dict(event_recall=round(x.event_recall.mean(), 3), f1=round(x.day_f1.mean(), 3),
                                delay=round(float(x.delay.mean()), 2) if x.delay.notna().any() else None,
                                offset=round(float(x.offset_at_detection.mean()), 2) if x.offset_at_detection.notna().any() else None,
                                fa=round(x.false_alarms.mean(), 2))
             for (c, r), x in e2.groupby(["config", "rate"])}
# ---- E3 other faults
e3 = rd("e3_101_120.csv")
out["e3"] = {f"{c}|{f}": dict(f1=ms(x.day_f1), event_recall=round(x.event_recall.mean(), 3), fa=round(x.false_alarms.mean(), 2),
                              delay=round(float(x.delay.mean()), 2) if x.delay.notna().any() else None)
             for (c, f), x in e3.groupby(["config", "fault"])}
w3 = e3.pivot_table(index="seed", columns=["config", "fault"], values="day_f1")
for f in ["step 1 % vol.", "stuck probe"]:
    paired(f"E3 {f}: DFN trt+norm vs peer trend", w3[("DFN, treatment + soil normalisation", f)], w3[("Peer trend, soil x treatment", f)])
# ---- E4 replicates
e4 = rd("e4_101_120.csv")
out["e4"] = {f"{c}|{r}": dict(f1=ms(x.day_f1), event_recall=round(x.event_recall.mean(), 3), fa=round(x.false_alarms.mean(), 2), n_plots=int(x.n_plots.iloc[0]))
             for (c, r), x in e4.groupby(["config", "replicates"])}
w4 = e4.pivot_table(index="seed", columns=["config", "replicates"], values="day_f1")
paired("E4 2 blocks: DFN trt+norm vs DFN soil x trt", w4[("DFN, treatment + soil normalisation", "2 blocks")], w4[("DFN, soil x treatment", "2 blocks")])
paired("E4 3 blocks: DFN trt+norm vs DFN soil x trt", w4[("DFN, treatment + soil normalisation", "3 blocks")], w4[("DFN, soil x treatment", "3 blocks")])
# ---- E5 soil parameter error
e5 = rd("e5_101_120.csv")
out["e5"] = {str(s): dict(f1=ms(x.day_f1), event_recall=round(x.event_recall.mean(), 3), fa=round(x.false_alarms.mean(), 2)) for s, x in e5.groupby("sigma")}
# ---- E6 data-driven groups
e6 = rd("e6_101_120.csv")
out["e6"] = {gname: dict(f1=ms(x.day_f1), event_recall=round(x.event_recall.mean(), 3), fa=round(x.false_alarms.mean(), 2),
                         purity=round(x.purity.mean(), 3), sizes=x.sizes.value_counts().index[0])
             for gname, x in e6.groupby("grouping")}
# ---- plausibility
pl = rd("plausibility.csv")
out["plaus"] = {c: [round(float(pl[c].mean()), 2), round(float(pl[c].std()), 2)] for c in pl.columns if c != "seed"}

adj = holm([x["p"] for x in tests])
for x, a in zip(tests, adj): x["p_holm"] = float(a)
out["tests"] = tests
json.dump(out, open(os.path.join(HERE, "summary3.json"), "w"), indent=1, default=float)
for x in tests: print(f"{x['test']:<55} {x['mean_a']:.3f} vs {x['mean_b']:.3f}  p={x['p']:.2g}  holm={x['p_holm']:.2g}")
print(json.dumps(out["e1_range_over_detectors"]), json.dumps(out["e1_range_over_levels"]))
