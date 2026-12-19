"""Figures 3-6 of the journal version (reads the CSV files in this folder)."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: pd.read_csv(os.path.join(HERE, f))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
GREY, BLUE, GREEN, DGREEN, OCHRE, RED = "#B7B7B0", "#8DA9C4", "#5B8C5A", "#2F6A3A", "#C08A22", "#A8483A"
def clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2)
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(HERE, name), bbox_inches="tight", facecolor="white", dpi=300); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: spike and drift benchmark
t = rd("test_results_rerun.csv")
fig, ax = plt.subplots(1, 3, figsize=(10, 3.0), gridspec_kw={"width_ratios": [1, 1.35, 1.35]})
sp = ["Range check", "Hampel filter", "SaQC (range + offset)", "Proposed"]
g = t[t.task == "spike"].groupby("method").f1
ax[0].bar(range(4), [g.mean()[m] for m in sp], yerr=[g.std()[m] for m in sp], color=[GREY, BLUE, GREEN, OCHRE], capsize=2, width=.65, error_kw=dict(lw=.8))
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["Range\ncheck", "Hampel\nfilter", "SaQC\n(range+offset)", "Rolling-\nmedian rule"], fontsize=6.5)
ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("F1 (hourly readings)"); ax[0].set_title("(a) Spike detection", fontsize=8, loc="left")
dr = ["Single-series trend", "SaQC drift-from-norm, all plots", "Peer trend, no gating", "Proposed", "SaQC drift-from-norm"]
lab = ["Single-\nseries\ntrend", "SaQC DFN,\nall plots\n(no design)", "Peer trend,\nno gate", "Peer trend\n+ gate", "SaQC DFN,\nsoil ×\ntreatment"]
col = [GREY, GREY, BLUE, OCHRE, GREEN]
d = t[t.task == "drift"].groupby("method")
ax[1].bar(range(5), [d.day_f1.mean()[m] for m in dr], yerr=[d.day_f1.std()[m] for m in dr], color=col, capsize=2, width=.65, error_kw=dict(lw=.8))
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(lab, fontsize=6.2); ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("F1 (plot-days)")
ax[1].set_title("(b) Drift detection", fontsize=8, loc="left")
ax[2].bar(range(5), [d.false_alarms.mean()[m] for m in dr], yerr=[d.false_alarms.std()[m] for m in dr], color=col, capsize=2, width=.65, error_kw=dict(lw=.8))
ax[2].set_xticks(range(5)); ax[2].set_xticklabels(lab, fontsize=6.2); ax[2].set_yscale("symlog", linthresh=1); ax[2].set_ylim(0, 150)
ax[2].set_yticks([0, 1, 2, 5, 10, 20, 50, 100]); ax[2].set_yticklabels(["0", "1", "2", "5", "10", "20", "50", "100"])
ax[2].set_ylabel("False-alarm episodes per season"); ax[2].set_title("(c) Drift false alarms", fontsize=8, loc="left")
for a in ax: clean(a)
save(fig, "fig_j3_benchmark.png")

# ---------------------------------------------------------------- Figure 4: metadata x detector, grouping
e1 = rd("e1_101_120.csv"); g = rd("grouping_results.csv"); gn = rd("grouping_normalized.csv")
levels = ["none", "soil only", "treatment only", "soil x treatment", "treatment + soil normalisation"]
llab = ["None\n(all plots,\nVWC)", "Soil only\n(all plots,\navailable water)", "Treatment only\n(treatment\ngroups, VWC)", "Soil ×\ntreatment\ngroups (VWC)", "Treatment\ngroups +\nsoil normalisation"]
dets = [("SaQC DFN", GREEN), ("Peer trend", OCHRE), ("Level shift", BLUE)]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1.3, 1]})
x = np.arange(5); w = 0.26
for k, (dname, c) in enumerate(dets):
    m = e1[e1.detector == dname].groupby("level").day_f1
    ax[0].bar(x + (k - 1) * w, [m.mean()[l] for l in levels], w, yerr=[m.std()[l] for l in levels], color=c, capsize=1.5, error_kw=dict(lw=.6), label=dname)
ax[0].set_xticks(x); ax[0].set_xticklabels(llab, fontsize=6.2); ax[0].set_ylim(0, 1.08); ax[0].set_ylabel("Drift F1 (plot-days)")
ax[0].set_title("(a) Design metadata given to three detectors", fontsize=8, loc="left"); ax[0].legend(fontsize=6.3, frameon=False, loc="upper left")
sch = [("all plots (24)", "All plots\n(24)"), ("random (4)", "Random\n(4)"), ("block, mixed treatments (6)", "Block,\nmixed trt (6)"), ("treatment (8)", "Treatment\n(8)"),
       ("treatment x cultivar (4)", "Treatment ×\ncultivar (4)"), ("soil x treatment (4)", "Soil ×\ntreatment (4)")]
x = np.arange(len(sch)); w = 0.38
dn = gn.groupby("scheme").day_f1; pt = g[g.method == "Peer trend + gate"].groupby("scheme").day_f1
ax[1].bar(x - w / 2, [dn.mean()[s] for s, _ in sch], w, yerr=[dn.std()[s] for s, _ in sch], color=GREEN, capsize=2, error_kw=dict(lw=.8), label="SaQC DFN, available water")
ax[1].bar(x + w / 2, [pt.mean()[s] for s, _ in sch], w, yerr=[pt.std()[s] for s, _ in sch], color=OCHRE, capsize=2, error_kw=dict(lw=.8), label="Peer trend, raw VWC")
ax[1].set_xticks(x); ax[1].set_xticklabels([l for _, l in sch], fontsize=6.2); ax[1].set_ylim(0, 1.08); ax[1].set_ylabel("Drift F1 (plot-days)")
ax[1].set_title("(b) Peer-group construction (group size)", fontsize=8, loc="left"); ax[1].legend(fontsize=6.3, frameon=False, loc="upper left")
for a in ax: clean(a)
save(fig, "fig_j4_metadata.png")

# ---------------------------------------------------------------- Figure 5: drift-rate sweep, online (causal) flags, strict scoring
e2 = rd("r6_101_120.csv")
cfgs5 = [("SaQC DFN, treatment + AW", DGREEN, "o", "DFN, treatment groups + soil normalisation"),
         ("SaQC DFN, soil x treatment", GREEN, "s", "DFN, soil × treatment groups"),
         ("Peer trend, soil x treatment", OCHRE, "^", "Peer trend, soil × treatment groups"),
         ("Level shift, treatment + AW", BLUE, "D", "Level shift, treatment groups + soil normalisation"),
         ("SaQC DFN, all plots (no design)", GREY, "x", "DFN, all plots (no design metadata)")]
fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
for c, colr, mk, lab in cfgs5:
    s = e2[e2.config == c].groupby("rate")
    ax[0].plot(s.event_recall.mean().index, s.event_recall.mean().values, marker=mk, color=colr, lw=1, ms=3.5, label=lab)
    ax[1].plot(s.f1.mean().index, s.f1.mean().values, marker=mk, color=colr, lw=1, ms=3.5)
    if c != "SaQC DFN, all plots (no design)":
        dl = s.delay.mean(); dl = dl[s.event_recall.mean() >= 0.25]
        ax[2].plot(dl.index, dl.values, marker=mk, color=colr, lw=1, ms=3.5)
ax[0].set_ylabel("Share of drift events detected"); ax[1].set_ylabel("F1 (plot-days, strict)"); ax[2].set_ylabel("Days from drift onset to first flag")
for a_, tt in zip(ax, ["(a) Event recall", "(b) Plot-day F1", "(c) Detection delay"]):
    a_.set_xlabel("Drift rate (% vol. per day)"); a_.set_title(tt, fontsize=8, loc="left"); clean(a_); a_.set_xticks([0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
ax[0].set_ylim(0, 1.05); ax[1].set_ylim(0, 1.05)
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=6.4, frameon=False, bbox_to_anchor=(0.5, -0.1))
save(fig, "fig_j5_rate.png")

# ---------------------------------------------------------------- Figure 6: replicates and soil parameter error
e4 = rd("e4_101_120.csv"); e5 = pd.concat([rd("r3_101_120.csv").rename(columns={"f1": "day_f1"})[["seed", "sigma", "day_f1"]], rd("e5_101_120.csv").query("sigma > 1")[["seed", "sigma", "day_f1"]]])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
reps = ["2 blocks", "3 blocks", "4 blocks"]; x = np.arange(3); w = 0.2
cfgs = [("DFN, treatment + soil normalisation", DGREEN, "o", "DFN, treatment groups + soil normalisation"),
        ("DFN, soil x treatment", GREEN, "s", "DFN, soil × treatment groups"),
        ("Peer trend, soil x treatment", OCHRE, "^", "Peer trend, soil × treatment groups"),
        ("Level shift, treatment + soil normalisation", BLUE, "D", "Level shift, treatment groups + soil normalisation")]
for k, (c, colr, _, lab) in enumerate(cfgs):
    s = e4[e4.config == c].groupby("replicates").day_f1
    ax[0].bar(x + (k - 1.5) * w, [s.mean()[r] for r in reps], w, yerr=[s.std()[r] for r in reps], color=colr, capsize=1.5, error_kw=dict(lw=.6), label=lab)
ax[0].text(0 - 0.5 * w, 0.02, "0.00", ha="center", fontsize=6)
ax[0].set_xticks(x); ax[0].set_xticklabels(["2 blocks (12 plots)", "3 blocks (18 plots)", "4 blocks (24 plots)"]); ax[0].set_ylim(0, 1.3); ax[0].set_yticks([0, .2, .4, .6, .8, 1.0])
ax[0].set_ylabel("Drift F1 (plot-days)"); ax[0].set_title("(a) Number of replicates", fontsize=8, loc="left"); ax[0].legend(fontsize=6, frameon=False, loc="upper left", ncol=2)
s = e5.groupby("sigma").day_f1
ax[1].errorbar(s.mean().index, s.mean().values, yerr=s.std().values, color=DGREEN, marker="o", ms=3.5, lw=1, capsize=2, label="DFN, treatment groups + soil normalisation")
ax[1].set_xticks([0, 0.5, 1, 2, 3, 4])
ref = e4[(e4.config == "DFN, soil x treatment") & (e4.replicates == "4 blocks")].day_f1.mean()
ax[1].axhline(ref, color=GREEN, ls="--", lw=0.9, label="DFN, soil × treatment groups (no soil parameters)")
ax[1].set_xlabel("SD of error in stored FC and WP (% vol.)"); ax[1].set_ylabel("Drift F1 (plot-days)"); ax[1].set_ylim(0, 1.05)
ax[1].set_title("(b) Error in stored soil hydraulic parameters", fontsize=8, loc="left"); ax[1].legend(fontsize=6, frameon=False, loc="upper right")
for a in ax: clean(a)
save(fig, "fig_j6_design.png")
print("ok")
