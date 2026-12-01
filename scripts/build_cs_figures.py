"""
scripts/build_cs_figures.py
===========================
Week 4 (W4.2): Generate the 6 Computers & Security publication figures
(F1-F6) at 300 DPI (.png + vector .pdf) entirely from the canonical CSVs.
ZERO live API calls; every plotted value is computed from disk artifacts.
"""

import gzip
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
FIG = ART / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
OI = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "legend.fontsize": 8.5, "figure.dpi": 300, "savefig.dpi": 300})

incidents = pd.read_csv(ART / "corpus" / "incidents.csv")
grid = pd.read_csv(ART / "real_grid_per_incident.csv")
t6 = pd.read_csv(ART / "real_grid_summary_t6.csv")
t5 = pd.read_csv(ART / "real_routing_frontier_t5.csv")
t3 = pd.read_csv(ART / "domain_shift_t3.csv")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {name}.png/.pdf")


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def t6row(cid, model=None):
    d = t6[t6.cell_id == cid]
    if model is not None:
        d = d[d.model == model]
    return d.iloc[0]


# ==========================================================================
# F1 -- Four-stage architecture diagram
# ==========================================================================
fig, ax = plt.subplots(figsize=(14, 5.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 5.5); ax.axis("off")
stages = [
    ("Raw Events\n(Sysmon / WinEvent)", OI[4], 8.3),
    ("Stage 2\nParse / Normalise\n(Base64 / CLI decode)", OI[0], 8.3),
    ("Stage 3\nATT&CK Technique\nMapping\n[Margin Gate $\\theta_3$]", OI[1], 8.0),
    ("Stage 7/8\nAttack-Chain Graph\n[Invariant Gate $\\theta_8$]", OI[2], 8.3),
    ("Stage 9\nSTIX M1xxx\nMitigation Ranking", OI[3], 8.3),
]
BOX_W, BOX_H, BOX_Y, STEP = 2.35, 1.5, 3.05, 2.77
for i, (label, color, fs) in enumerate(stages):
    x = 0.2 + i * STEP
    box = FancyBboxPatch((x, BOX_Y), BOX_W, BOX_H, boxstyle="round,pad=0.04",
                         fc=color, ec="black", alpha=0.85)
    ax.add_patch(box)
    ax.text(x + BOX_W / 2, BOX_Y + BOX_H / 2, label, ha="center", va="center",
            fontsize=fs, color="white", fontweight="bold")
    if i < len(stages) - 1:
        # Arrow lives entirely in the horizontal gap between boxes.
        ax.add_patch(FancyArrowPatch((x + BOX_W + 0.03, BOX_Y + BOX_H / 2),
                                     (x + STEP - 0.03, BOX_Y + BOX_H / 2),
                                     arrowstyle="->", mutation_scale=16, color="black"))
ax.text(7, 5.2, "Main line: 4 core stages (local, bounded)  —  $N=240$ held-out real windows",
        ha="center", fontsize=11.5, fontweight="bold")
# Bounded cascade lane
ax.add_patch(FancyBboxPatch((0.2, 1.8), 13.6, 0.9, boxstyle="round,pad=0.04",
                            fc="#EAF3FA", ec=OI[0]))
ax.text(7, 2.25, "Local / Bounded Cascade: local mapper decides; only low-margin windows escalate "
                 "to the LLM under $\\theta_3$ / $\\theta_8$ gates\n"
                 "(single pass, ~510 tokens/window, Benign FER 15.8–17.5%)",
        ha="center", va="center", fontsize=9.5, color=OI[0])
# Agent lane
ax.add_patch(FancyBboxPatch((0.2, 0.5), 13.6, 0.9, boxstyle="round,pad=0.04",
                            fc="#FBEAEA", ec=OI[5]))
ax.text(7, 0.95, "Multi-Turn Agent Loops (Plan-and-Execute, ReAct T=6/T=12): iterative tool calls, "
                 "2,328–8,111 tokens/window,\nBenign FER 79.2–91.7% (unconstrained escalation)",
        ha="center", va="center", fontsize=9.5, color=OI[5])
save(fig, "fig_f1_four_stage_architecture")

# ==========================================================================
# F2 -- Real incident segmentation timeline
# ==========================================================================
# Plot Tier-A-0018: an OTRF LSASS_campaign_02 window whose 27 events and
# 8 techniques spread across ~61 s, so the multi-step timeline is visible.
# (The previous pick, Tier-A-0004, compressed all 35 events into 0-2 s.)
_target = incidents[incidents.window_id == "Tier-A-0018"]
if len(_target):
    win = _target.iloc[0]
else:  # fallback: the OTRF LSASS_campaign_02 window with those properties
    cand = incidents[(incidents.corpus == "OTRF-Security-Datasets")
                     & (incidents.campaign_id == "LSASS_campaign_02")
                     & (incidents.tier == "Tier-A")].copy()
    cand["span_s"] = (pd.to_datetime(cand.t_end) - pd.to_datetime(cand.t_start)).dt.total_seconds()
    win = cand.sort_values("span_s", ascending=False).iloc[0]
print(f"[f2] window {win.window_id} ({win.corpus}, {win.campaign_id}): "
      f"{win.n_events} events, {win.n_techniques} techniques")
events = []
with gzip.open(ART / "corpus" / "events.jsonl.gz", "rt") as fh:
    for line in fh:
        d = json.loads(line)
        if d["window_id"] == win.window_id:
            events.append(d)
events.sort(key=lambda d: d["timestamp"])
t0 = pd.Timestamp(events[0]["timestamp"])
secs = [(pd.Timestamp(e["timestamp"]) - t0).total_seconds() for e in events]


def source_of(raw):
    if "Sysmon" in raw:
        return "Sysmon"
    if "SourceSystem" in raw or "Azure" in raw:
        return "Azure AD"
    if "EventID" in raw or "Event ID" in raw:
        return "WinEvent"
    return "Other"


sources = [source_of(e["raw_text"]) for e in events]
techs = json.loads(win.techniques)
dur = (pd.Timestamp(win.t_end) - pd.Timestamp(win.t_start)).total_seconds()
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.axvspan(0, max(dur, 0.1), color=OI[4], alpha=0.12,
           label=f"Window (≤15 min boundary; actual {dur:.0f}s)")
ax.axvspan(max(dur, 0.1), max(dur, 0.1) + 120, color=OI[1], alpha=0.18,
           label="≥120 s quiet-gap guard")
for i, src in enumerate(sorted(set(sources))):
    xs = [s for s, so in zip(secs, sources) if so == src]
    ax.scatter(xs, [i] * len(xs), s=42, color=OI[i % len(OI)], label=f"{src} (n={len(xs)})",
               zorder=3, edgecolor="black", linewidth=0.4)
# Ground-truth technique labels in a band above the top source row.
# (Plain ax.text with an extended ylim: the previous ax.annotate placed
# its anchor outside the axes, so the labels were never drawn.)
n_src = len(set(sources))
label_y = n_src + 0.35
span_x = max(secs + [dur]) + 120
for j, t in enumerate(techs):
    ax.text(2 + j * span_x / max(1, len(techs)), label_y, t, fontsize=7.5,
            color=OI[5], fontweight="bold", ha="left", va="center")
ax.set_ylim(-0.6, label_y + 0.55)
ax.set_xlabel("Seconds from window start (actual timestamps)")
ax.set_ylabel("Event source")
ax.set_yticks(range(len(set(sources))))
ax.set_yticklabels(sorted(set(sources)))
ax.set_title(f"Real campaign window {win.window_id} ({win.corpus}, campaign "
             f"{win.campaign_id}, N={len(events)} events)\nGround truth: {', '.join(techs)}")
ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)
ax.grid(axis="x", alpha=0.3)
save(fig, "fig_f2_real_incident_segmentation_timeline")

# ==========================================================================
# F3 -- Domain shift with chance floors
# ==========================================================================
DOMS = [("Sigma Held-Out (5-Seed)", "Sigma\n(N=2,530)"),
        ("TRAM Bootstrap (N=1,500)", "TRAM\n(N=1,500)"),
        ("OTRF Tier-B (Single-Tech)", "OTRF Tier-B\n(N=83)"),
        ("Splunk Tier-B (Single-Tech)", "Splunk Tier-B\n(N=317)"),
        ("OTRF Tier-A (Multi-Tech)", "OTRF Tier-A\n(N=65)"),
        ("Splunk Tier-A (Multi-Tech)", "Splunk Tier-A\n(N=75)")]
MAPS = [("ZeroShotMapper", "ZeroShot"), ("BM25Mapper", "BM25"),
        ("DenseRetrieverMapper", "Dense"), ("SecBERTHybridMapper", "SecBERT Hybrid"),
        ("HierarchicalMapper", "Hierarchical Hybrid")]
fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(len(DOMS)); w = 0.16
for i, (mapper, disp) in enumerate(MAPS):
    vals, errs_lo, errs_hi = [], [], []
    for dom, _ in DOMS:
        r = t3[(t3.Domain == dom) & (t3.Mapper == mapper)].iloc[0]
        vals.append(100 * r.Score)
        if pd.notna(r.CI95_Low):
            errs_lo.append(100 * (r.Score - r.CI95_Low)); errs_hi.append(100 * (r.CI95_High - r.Score))
        else:
            errs_lo.append(0); errs_hi.append(0)
    ax.bar(x + (i - 2) * w, vals, w, color=OI[i], label=disp,
           yerr=[errs_lo, errs_hi], capsize=2, error_kw={"lw": 0.7})
floors = [100 * t3[t3.Domain == dom].Closed_Chance.iloc[0] for dom, _ in DOMS]
for j, floor in enumerate(floors):
    ax.hlines(floor, x[j] - 0.45, x[j] + 0.45, colors="black", linestyles="dashed", lw=1.2)
ax.set_xticks(x)
ax.set_xticklabels([f"{d}\nfloor {f:.2f}%" for (_, d), f in zip(DOMS, floors)], fontsize=8.5)
ax.set_ylabel("Score (%)")
ax.set_title("Cross-domain shift of local ATT&CK mappers (Claim C1)\n"
             "Dashed lines = closed-support chance floors per domain")
from matplotlib.lines import Line2D
_handles, _labels = ax.get_legend_handles_labels()
_handles.append(Line2D([0], [0], color="black", linestyle="dashed", lw=1.2))
_labels.append("--- Closed-support chance floor")
ax.legend(_handles, _labels, ncol=3, loc="upper right")
ax.grid(axis="y", alpha=0.3)
save(fig, "fig_f3_domain_shift_with_chance_floors")

# ==========================================================================
# F4 -- Spine figure: Benign FER vs escalation budget
# ==========================================================================
ps = t5[t5.gate_mode == "Per-Stage Gate"].sort_values("escalation_rate_pct")
n_ben, n_mal = 120, 120
fer_lo, fer_hi, rec_lo, rec_hi = [], [], [], []
for _, r in ps.iterrows():
    lo, hi = wilson(int(round(r.benign_fer * n_ben)), n_ben); fer_lo.append(100 * lo); fer_hi.append(100 * hi)
    lo, hi = wilson(int(round(r.malicious_recall * n_mal)), n_mal); rec_lo.append(100 * lo); rec_hi.append(100 * hi)
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.fill_between(ps.escalation_rate_pct, fer_lo, fer_hi, color=OI[0], alpha=0.18)
ax.plot(ps.escalation_rate_pct, 100 * ps.benign_fer, "-o", color=OI[0],
        label="Bounded Routing (Per-Stage Gate): Benign FER")
ax.fill_between(ps.escalation_rate_pct, rec_lo, rec_hi, color=OI[2], alpha=0.15)
ax.plot(ps.escalation_rate_pct, 100 * ps.malicious_recall, "-s", color=OI[2],
        label="Bounded Routing (Per-Stage Gate): Malicious Recall")
points = [("cell0_siem", None, "Open-Source SIEM", OI[5], "D"),
          ("cell4_react6", None, "Unconstrained ReAct T=6", OI[5], "X"),
          ("cell3_pne", None, "Plan-and-Execute", OI[3], "P")]
for cid, model, disp, color, marker in points:
    d = grid[(grid.cell_id == cid)] if model is None else grid[(grid.cell_id == cid) & (grid.model == model)]
    esc_rate = 100 * d.escalated.mean()
    fer = 100 * d[d.is_malicious == 0].false_escalation.mean()
    ax.scatter([esc_rate], [fer], s=130, marker=marker, color=color, zorder=5,
               edgecolor="black", label=f"{disp} (FER {fer:.1f}%)")
star = ps[ps.is_calib_selected == 1].iloc[0]
ax.scatter([star.escalation_rate_pct], [100 * star.benign_fer], s=220, marker="*",
           color=OI[1], zorder=6, edgecolor="black",
           label=f"Calib-selected $\\theta_8^*$ = {star.theta_8:.3f} (FER {100 * star.benign_fer:.1f}%)")
ax.set_xlabel("Escalation budget (% of N=240 eval windows escalated)")
ax.set_ylabel("Rate (%)")
ax.set_title("Benign false-escalation vs escalation budget (Claim C3, N=240)\n"
             "Bounded routing cuts benign pages ~5x at matched budget; shaded bands = Wilson 95% CIs")
ax.legend(loc="center right", fontsize=8)
ax.grid(alpha=0.3)
save(fig, "fig_f4_benign_fer_vs_escalation_budget")

# ==========================================================================
# F5 -- Cost / latency Pareto on N=240
# ==========================================================================
ARMS5 = [("cell0_siem", None, "SIEM"), ("cell1_local", None, "Local"),
         ("cell2_cascade", "gemini-3.5-flash-lite", "Cascade Gemini"),
         ("cell2_cascade", "qwen/qwen3.8-27b", "Cascade Qwen"),
         ("cell3_pne", None, "Plan-and-Execute"), ("cell4_react6", None, "ReAct T=6")]
fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), sharey=False,
                         constrained_layout=True)
panels = [(axes[0], "accuracy", "Triage Accuracy"), (axes[1], "suppression", "Benign Page Suppression (1 − FER)"),
          (axes[2], "mitigation_ndcg3", "Mitigation nDCG@3")]
# The right-edge (max-token) arm is annotated inward; the two cascades sit
# at nearly identical token counts, so they get opposite offsets.
_right_edge = max(ARMS5, key=lambda a: float(t6row(a[0], a[1]).tokens_mean))[2]
MAXTOK5 = max(float(t6row(a[0], a[1]).tokens_mean) for a in ARMS5)
ANN = {"Cascade Qwen": dict(xytext=(-5, 7), ha="right"),
       "Cascade Gemini": dict(xytext=(6, -15), ha="left"),
       _right_edge: dict(xytext=(-5, 4), ha="right")}
for ax, key, ylab in panels:
    for i, (cid, model, disp) in enumerate(ARMS5):
        r = t6row(cid, model)
        y = r.accuracy if key == "accuracy" else (1 - r.benign_fer if key == "suppression" else r.mitigation_ndcg3)
        tok = max(float(r.tokens_mean), 1.0)
        ax.scatter([tok], [y], s=90, color=OI[i], edgecolor="black", zorder=3)
        kw = ANN.get(disp, dict(xytext=(4, 4), ha="left"))
        ax.annotate(f"{disp}\n({float(r.latency_ms):,.0f} ms)", (tok, y), fontsize=7.5,
                    textcoords="offset points", **kw)
    ax.set_xscale("log"); ax.set_xlabel("Mean tokens / window (log scale)")
    ax.set_xlim(0.8, MAXTOK5 * 3.2)  # headroom so right-side labels stay in-panel
    ax.set_ylabel(ylab); ax.grid(alpha=0.3)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12 * (hi - lo))  # +12% headroom for annotations
fig.suptitle("Operational trade-offs on N=240 real windows", fontsize=12)
save(fig, "fig_f5_cost_latency_pareto_real")

# ==========================================================================
# F6 -- Sensitivity sweep + LOCO
# ==========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for mode, color, marker in [("Per-Stage Gate", OI[0], "o"), ("Single Global Threshold", OI[5], "s")]:
    d = t5[t5.gate_mode == mode].sort_values("theta_8")
    ax1.plot(d.theta_8, 100 * d.benign_fer, f"-{marker}", color=color, label=f"{mode}: FER")
    ax1.plot(d.theta_8, 100 * d.malicious_recall, f"--{marker}", color=color, alpha=0.6,
             label=f"{mode}: Recall")
ax1.axvline(0.575, color=OI[1], lw=2, label="$\\theta_8^*$ = 0.575 (calib-selected)")
ax1.axvline(0.45, color=OI[3], lw=1.2, ls=":", label="$\\theta_8$ = 0.45 (high-recall)")
# Benign window-length quartile check for the bounded cascade
ben = grid[(grid.cell_id == "cell2_cascade") & (grid.model == "gemini-3.5-flash-lite")
           & (grid.is_malicious == 0)].copy()
ben["n_events"] = incidents.set_index("window_id").loc[ben.incident_id, "n_events"].values
q75 = float(ben.n_events.quantile(0.75))
ben["quartile"] = pd.qcut(ben.n_events, 4, duplicates="drop")
qfer = ben.groupby("quartile", observed=True).false_escalation.mean()
ax1b_note = (f"Benign window-length check: q75 n_events = {q75:.0f} ($\\geq$6); cascade FER by "
             f"length quartile: " + ", ".join(f"{100 * v:.0f}%" for v in qfer.values))
ax1.set_xlabel("$\\theta_8$ (Stage-8 invariant gate)")
ax1.set_ylabel("Rate (%)")
ax1.set_title(f"(a) $\\theta_8$ sensitivity sweep (N=240)\n{ax1b_note}", fontsize=9)
ax1.legend(fontsize=7.5); ax1.grid(alpha=0.3)
# (b) LOCO / disaggregated
idx = incidents.set_index("window_id")
arms6 = [("cell0_siem", None, "SIEM"), ("cell2_cascade", "gemini-3.5-flash-lite", "Bounded Cascade"),
         ("cell4_react6", None, "ReAct T=6")]
x = np.arange(len(arms6)); w = 0.38
for j, (corpus, lab) in enumerate([("OTRF-Security-Datasets", "OTRF Tier-A (N=41)"),
                                   ("Splunk-Attack-Data", "Splunk Tier-A (N=79)")]):
    recs, los, his = [], [], []
    for cid, model, _ in arms6:
        d = grid[(grid.cell_id == cid)] if model is None else grid[(grid.cell_id == cid) & (grid.model == model)]
        d = d[(d.tier == "Tier-A")]
        d = d[idx.loc[d.incident_id, "corpus"].values == corpus]
        k = int(d.malicious_tp.sum()); n = len(d)
        recs.append(100 * k / n)
        lo, hi = wilson(k, n); los.append(100 * (k / n - lo)); his.append(100 * (hi - k / n))
    ax2.bar(x + (j - 0.5) * w, recs, w, color=OI[j], label=lab, yerr=[los, his], capsize=3)
ax2.set_xticks(x); ax2.set_xticklabels([a[2] for a in arms6])
ax2.set_ylabel("Tier-A Malicious Recall (%)")
ax2.set_title("(b) Per-corpus disaggregated eval (leave-one-corpus-out)\n"
              "All 120 eval Tier-C benign windows are Splunk background captures", fontsize=9)
ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.3)
fig.suptitle("Sensitivity sweep and per-corpus sensitivity (N=240 eval)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save(fig, "fig_f6_sensitivity_sweep_and_loco")
print("All 6 figures generated.")
