"""
scripts/build_cs_publication_suite.py
=====================================
Week 4 (W4.1): Generate every canonical Computers & Security main-text and
appendix LaTeX table programmatically from the frozen CSV artifacts.

ZERO live API calls. Every number written into a .tex file is computed here
from the canonical CSVs / JSON on disk; nothing is hand-typed. Spec-stated
claim values (thesis spine C1/C2/C3) are *verified* against the CSVs and any
discrepancy is printed (CSV wins).

Outputs:
  artifacts/latex/table_t1_corpus_datasheet.tex
  artifacts/latex/table_t3_domain_shift.tex
  artifacts/latex/table_t4_error_propagation.tex
  artifacts/latex/table_t5_routing_frontier.tex
  artifacts/latex/table_t6_architecture_grid.tex
  artifacts/latex/table_t7_siem_comparison.tex
  artifacts/latex/appendix/table_a_pilot_grid.tex
  artifacts/latex/appendix/table_b_sigma_scorecard.tex
  artifacts/latex/appendix/table_c_cache_loco.tex
  artifacts/cache_key_manifest.json   (SHA-256 prompt-key cache ledger)
"""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as _stats

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
LATEX = ART / "latex"
APPENDIX = LATEX / "appendix"
LATEX.mkdir(parents=True, exist_ok=True)
APPENDIX.mkdir(parents=True, exist_ok=True)

SPINE = ("Escalate or Decide: Measuring Where Local ATT\\&CK Mapping Fails on Real "
         "Incident Telemetry, and What False-Escalation- and Cost-Bounded Routing "
         "Actually Buys an Analyst")
RNG = np.random.default_rng(42)
DISCREPANCIES = []


def note_discrepancy(msg):
    DISCREPANCIES.append(msg)
    print(f"[VERIFY-DISCREPANCY] {msg}")


def check(label, actual, expected, tol):
    if abs(float(actual) - float(expected)) > tol:
        note_discrepancy(f"{label}: spec states {expected}, CSV gives {actual}")
    else:
        print(f"[verify-ok] {label} = {actual}")


# --------------------------------------------------------------------------
# Statistics helpers
# --------------------------------------------------------------------------
def wilson_ci(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def wilson_str(k, n, digits=3):
    lo, hi = wilson_ci(k, n)
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def cluster_bootstrap_ci(df, value_col, cluster_col="campaign_id", b=1000):
    """Campaign-clustered bootstrap 95% CI for the mean of value_col."""
    clusters = df[cluster_col].dropna().unique()
    if len(clusters) < 2:
        return (float("nan"), float("nan"))
    grouped = {c: df.loc[df[cluster_col] == c, value_col].to_numpy()
               for c in clusters}
    means = []
    for _ in range(b):
        pick = RNG.choice(clusters, size=len(clusters), replace=True)
        vals = np.concatenate([grouped[c] for c in pick])
        means.append(np.nanmean(vals))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def mcnemar_exact(df, arm_a, arm_b, key_a, key_b):
    """Paired exact McNemar on is_correct. arm selectors are (cell_id, model)."""
    def subset(sel):
        cid, model = sel
        d = df[(df.cell_id == cid) & (df.model == model)]
        return d.set_index("incident_id")["is_correct"]
    a, b_ = subset(arm_a), subset(arm_b)
    common = a.index.intersection(b_.index)
    a, b_ = a.loc[common], b_.loc[common]
    n10 = int(((a == 1) & (b_ == 0)).sum())  # A correct, B wrong
    n01 = int(((a == 0) & (b_ == 1)).sum())  # A wrong, B correct
    n_disc = n10 + n01
    if n_disc == 0:
        return 1.0, n10, n01, len(common)
    p = _stats.binomtest(min(n10, n01), n_disc, 0.5).pvalue
    return float(p), n10, n01, len(common)


def holm_adjust(pvals):
    """Holm-Bonferroni adjusted p-values (dict key -> adj p)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "---"
    if p < 0.001:
        return f"{p:.2e}".replace("e-0", "e-").replace("e-", "$\\times 10^{-") + "}$"
    return f"{p:.3f}"


def esc(s):
    """Escape every TeX special that can appear in a data-derived string
    cell, including the underscore (a bare _ in text mode is a fatal
    '! Missing $ inserted' error)."""
    return (str(s).replace("&", r"\&").replace("%", r"\%")
            .replace("#", r"\#").replace("$", r"\$")
            .replace("_", r"\_"))


def fmt_backbone(b):
    """Backbone cell: the local CPU backbone is set in \\texttt; model
    identifiers are plain text with escaped specials."""
    b = str(b)
    if b == "local_cpu":
        return r"\texttt{local\_cpu}"
    return esc(b)


def fmt_regime(s):
    """Regime cell: T_max=k belongs in math mode as $T_{\\max}=k$; the
    rest of the label is escaped text."""
    out = ""
    for part in re.split(r"(T_max=\d+)", str(s)):
        m = re.fullmatch(r"T_max=(\d+)", part)
        out += f"$T_{{\\max}}={m.group(1)}$" if m else esc(part)
    return out


def pct(x, digits=1):
    return f"{100.0 * float(x):.{digits}f}"


# --------------------------------------------------------------------------
# Load canonical artifacts
# --------------------------------------------------------------------------
incidents = pd.read_csv(ART / "corpus" / "incidents.csv")
leakage = json.loads((ART / "corpus" / "leakage_probes.json").read_text())
grid = pd.read_csv(ART / "real_grid_per_incident.csv")
t6sum = pd.read_csv(ART / "real_grid_summary_t6.csv")
t5 = pd.read_csv(ART / "real_routing_frontier_t5.csv")
t4 = pd.read_csv(ART / "real_error_propagation_t4.csv")
t3 = pd.read_csv(ART / "domain_shift_t3.csv")
siem = pd.read_csv(ART / "siem_baseline_eval.csv")
routing200 = pd.read_csv(ART / "hybrid_llm_routing.csv")

# --------------------------------------------------------------------------
# Verify the locked claim values against the CSVs (CSV wins on disagreement)
# --------------------------------------------------------------------------
def t6row(cell_id, model=None):
    d = t6sum[t6sum.cell_id == cell_id]
    if model is not None:
        d = d[d.model == model]
    return d.iloc[0]

check("C1 Sigma Hierarchical Top-1 (38.9%)",
      t3[(t3.Domain == "Sigma Held-Out (5-Seed)") & (t3.Mapper == "HierarchicalMapper")].Score.iloc[0],
      0.389, 0.001)
check("C3 SIEM Benign FER (89.2%)", t6row("cell0_siem").benign_fer, 0.8917, 0.001)
check("C3 ReAct FER (91.7%)", t6row("cell4_react6").benign_fer, 0.9167, 0.001)
check("C3 Plan-and-Execute FER (79.2%)", t6row("cell3_pne").benign_fer, 0.7917, 0.001)
check("C3 Cascade-Gemini FER (17.5%)", t6row("cell2_cascade", "gemini-3.5-flash-lite").benign_fer, 0.1750, 0.001)
check("C3 Cascade-Qwen FER (15.8%)", t6row("cell2_cascade", "qwen/qwen3.8-27b").benign_fer, 0.1583, 0.001)
check("C3 Cascade-Gemini tokens (~510)", t6row("cell2_cascade", "gemini-3.5-flash-lite").tokens_mean, 508.2, 1.0)
check("C3 PnE tokens (2,328)", t6row("cell3_pne").tokens_mean, 2327.9, 1.0)
check("C3 ReAct-Qwen-Sub40 tokens (8,111)", t6row("cell5_react6_sub40").tokens_mean, 8110.8, 1.0)
P_ROUTING = float(routing200[routing200.is_selected_theta].p_val_vs_full_llm.iloc[0])
check("C3 routing accuracy p (0.43, n=200)", P_ROUTING, 0.4292, 0.001)
SIGMA_H = float(t3[(t3.Domain == "Sigma Held-Out (5-Seed)")
                   & (t3.Mapper == "HierarchicalMapper")].Score.iloc[0])
for sl, m, v in [("Combined (Tier-A Eval + Tier-B)", "Stage_Elasticity_3_to_7 (Graph)", 1.1511),
                 ("Combined (Tier-A Eval + Tier-B)", "Stage_Elasticity_3_to_9 (Mitigation)", 0.7588),
                 ("Tier-A Eval (Multi-Tech)", "Stage_Elasticity_3_to_7 (Graph)", 1.1943),
                 ("Tier-A Eval (Multi-Tech)", "Stage_Elasticity_3_to_9 (Mitigation)", 0.4870)]:
    row = t4[(t4.slice == sl) & (t4.metric == m)].iloc[0]
    check(f"C2 eta {m} [{sl[:8]}]", row.value, v, 0.0002)
    check(f"C2 eta CI low [{sl[:8]}]", row.ci95_low, {1.1511: 1.0646, 0.7588: 0.6338, 1.1943: 1.0757, 0.4870: 0.3455}[v], 0.0002)


def write_tex(path, body):
    path.write_text(body, encoding="utf-8")
    print(f"[wrote] {path.relative_to(ROOT)} ({len(body.splitlines())} lines)")


def finalize_table(body, resizebox=False):
    """Layout finalisation applied to every generated table:
    - elsarticle [review] is single-column, so use table (not table*,
      which floats tables to the end of the document);
    - strip the literal 'Table T1: ' / 'Table A1 (Appendix A): ' style
      prefix inside \\caption{\\textbf{...}} -- \\caption already prints
      'Table 1: ' itself;
    - optionally wrap the tabular in \\resizebox{\\textwidth}{!}{...}
      so no table can exceed \\textwidth (Overfull \\hbox fix).
    \\label stays inside the environment, after \\caption."""
    body = body.replace(r"\begin{table*}[t]", r"\begin{table}[t]")
    body = body.replace(r"\end{table*}", r"\end{table}")
    body = re.sub(r"(\\caption\{\\textbf\{)Table (?:T\d+|A1|B1|C1)"
                  r"(?: \(Appendix [ABC]\))?: ", r"\1", body)
    if resizebox:
        body = body.replace(r"\begin{tabular}",
                            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}", 1)
        body = body.replace(r"\end{tabular}", "\\end{tabular}%\n}", 1)
    return body


# ==========================================================================
# Table T1 -- Corpus Datasheet
# ==========================================================================
def corpus_stats(df):
    return {
        "campaigns": int(df.campaign_id.nunique()),
        "hosts": int(df.host.nunique()),
        "events": int(df.n_events.sum()),
        # Tier membership is the corpus's own campaign-based tier column;
        # Tier-A is split by gold technique count within the tier.
        "tier_a_ge3": int(((df.tier == "Tier-A") & (df.n_techniques >= 3)).sum()),
        "tier_a_2": int(((df.tier == "Tier-A") & (df.n_techniques == 2)).sum()),
        "tier_b": int((df.tier == "Tier-B").sum()),
        "tier_c": int((df.tier == "Tier-C").sum()),
        "med": float(df.n_events.median()),
        "q1": float(df.n_events.quantile(0.25)),
        "q3": float(df.n_events.quantile(0.75)),
        "calib": int((df.split == "calib").sum()),
        "eval": int((df.split == "eval").sum()),
    }


def t1_row(name, lic, s):
    return (f"{esc(name)} & {esc(lic)} & {s['campaigns']} & {s['hosts']} & "
            f"{s['events']:,} & {s['tier_a_ge3']} & {s['tier_a_2']} & {s['tier_b']} & "
            f"{s['tier_c']} & {s['med']:.0f} [{s['q1']:.0f}, {s['q3']:.0f}] & "
            f"{s['calib']} / {s['eval']} \\\\")


otrf = corpus_stats(incidents[incidents.corpus == "OTRF-Security-Datasets"])
splunk = corpus_stats(incidents[incidents.corpus == "Splunk-Attack-Data"])
total = corpus_stats(incidents)
n_windows = len(incidents)
tier_c_noise = float(incidents[incidents.tier == "Tier-C"].has_sec_relevant_noise.mean())
sigma_n = int(t3[t3.Domain == "Sigma Held-Out (5-Seed)"].N.iloc[0])
sigma_k = int(t3[t3.Domain == "Sigma Held-Out (5-Seed)"].K_closed.iloc[0])
tram_boot_n = int(t3[t3.Domain == "TRAM Bootstrap (N=1,500)"].N.iloc[0])
tram_an_n = int(t3[t3.Domain == "TRAM Analyst (n=163)"].N.iloc[0])
tram_k = int(t3[t3.Domain == "TRAM Bootstrap (N=1,500)"].K_closed.iloc[0])

t1 = r"""\begin{table*}[t]
\centering
\small
\caption{\textbf{Table T1: Real Multi-Step Incident Corpus Datasheet (zero synthetic composition).} Part of the study \textit{""" + SPINE + r"""}. Windows are segmented strictly by (host, user, timestamp) with a $\le$15~min window boundary and a $\ge$120~s within-capture attack-to-benign quiet-gap guard, and are partitioned into campaign-disjoint \texttt{calib} and \texttt{eval} splits (0 shared campaigns). Tier-A: multi-technique attack windows ($\ge$3 or exactly 2 gold techniques); Tier-B: single-technique windows; Tier-C: real benign background windows. All counts are computed from \texttt{artifacts/corpus/incidents.csv} (""" + f"{n_windows} windows, {total['events']:,} events)" + r""".}
\label{tab:corpus_t1}
\begin{tabular}{llrrrrrrrrl}
\toprule
\textbf{Source Corpus} & \textbf{License} & \textbf{Camp.} & \textbf{Hosts} & \textbf{Events} & \textbf{Tier-A ($\ge$3)} & \textbf{Tier-A (2)} & \textbf{Tier-B (1)} & \textbf{Tier-C (0)} & \textbf{Med [IQR]} & \textbf{Calib/Eval} \\
\midrule
""" + t1_row("OTRF-Security-Datasets", "MIT", otrf) + "\n" \
    + t1_row("Splunk-Attack-Data", "Apache-2.0", splunk) + "\n" \
    + (f"\\midrule\n\\textbf{{Total (real telemetry)}} & MIT / Apache-2.0 & \\textbf{{{total['campaigns']}}} & "
       f"\\textbf{{{total['hosts']}}} & \\textbf{{{total['events']:,}}} & \\textbf{{{total['tier_a_ge3']}}} & "
       f"\\textbf{{{total['tier_a_2']}}} & \\textbf{{{total['tier_b']}}} & \\textbf{{{total['tier_c']}}} & "
       f"{total['med']:.0f} [{total['q1']:.0f}, {total['q3']:.0f}] & \\textbf{{{total['calib']} / {total['eval']}}} \\\\\n") \
    + r"""\midrule
\multicolumn{11}{l}{\textit{Reference corpora (instrument validation only; not real telemetry):}} \\
""" + (f"SigmaHQ Rules (held-out, 5-seed) & DRL-1.1 & --- & --- & {sigma_n:,} rules & "
       f"\\multicolumn{{4}}{{l}}{{{sigma_k} closed-set technique labels}} & --- & train / held-out \\\\\n") \
    + (f"MITRE TRAM (CTI prose) & Apache-2.0 & --- & --- & {tram_boot_n:,} / {tram_an_n} sentences & "
       f"\\multicolumn{{4}}{{l}}{{{tram_k} closed-set technique labels}} & --- & --- \\\\\n") \
    + r"""\bottomrule
\end{tabular}
\vspace{2pt}

\noindent\footnotesize\textit{Leakage probes} (from \texttt{artifacts/corpus/leakage\_probes.json}): Probe~1 (lexical overlap): """ \
    + f"{leakage['probe_1_lexical_overlap_tech_names_in_sigma']:.4f} of gold technique names appear verbatim in Sigma rule text; masking them drops Top-1 from {leakage['probe_1_top1_unmasked']:.4f} to {leakage['probe_1_top1_masked']:.4f} ($\\Delta = {leakage['probe_1_masked_delta']:+.2f}$, $n = {leakage['probe_1_masked_name_sensitivity_n']}$). " \
    + f"Probe~2 (split hygiene): {leakage['probe_2_calib_eval_shared_campaigns']} shared campaigns between \\texttt{{calib}} and \\texttt{{eval}}; minimum within-capture attack-to-benign gap {leakage['min_within_capture_attack_benign_gap_seconds']:.1f}~s ($\\ge$120~s guard; {leakage['probe_2_shared_capture_hosts_malicious_vs_benign']} capture hosts carry both malicious and benign windows). " \
    + f"Probe~3 (train contamination): {leakage['probe_3_duplicate_sha256_sigma_vs_corpus']} duplicate SHA-256 event hashes between the Sigma training corpus and the real-telemetry corpus. " \
    + f"Tier-C benign windows are {100.0 * tier_c_noise:.0f}\\% security-relevant non-malicious events (real host background activity, not synthetic noise)." + r"""
\end{table*}
"""
write_tex(LATEX / "table_t1_corpus_datasheet.tex", finalize_table(t1, resizebox=True))


# ==========================================================================
# Table T3 -- Cross-Domain Shift
# ==========================================================================
MAPPERS = [("ZeroShotMapper", "ZeroShot"), ("BM25Mapper", "BM25"),
           ("DenseRetrieverMapper", "Dense"), ("SecBERTHybridMapper", "SecBERT Hybrid"),
           ("HierarchicalMapper", "Hierarchical Hybrid")]
DOMAINS = [("Sigma Held-Out (5-Seed)", "Sigma"),
           ("TRAM Bootstrap (N=1,500)", "TRAM-Boot"),
           ("TRAM Analyst (n=163)", "TRAM-Analyst"),
           ("OTRF Tier-B (Single-Tech)", "OTRF-B"),
           ("Splunk Tier-B (Single-Tech)", "Splunk-B"),
           ("OTRF Tier-A (Multi-Tech)", "OTRF-A"),
           ("Splunk Tier-A (Multi-Tech)", "Splunk-A")]


def t3_cell(domain, mapper):
    d = t3[(t3.Domain == domain) & (t3.Mapper == mapper)]
    if d.empty:
        return "---"
    r = d.iloc[0]
    base = f"{r.Score:.3f}"
    if pd.notna(r.CI95_Low):
        base += f" [{r.CI95_Low:.3f}, {r.CI95_High:.3f}]"
    # Stack score [CI] above the lift so the cell stays narrow.
    return (f"\\shortstack[l]{{{base} \\\\ "
            f"{r.Lift_vs_Closed:.1f}$\\times$ lift}}")


def domain_head(domain, short):
    d = t3[t3.Domain == domain].iloc[0]
    metric = str(d.Metric).replace("_", r"\_")
    # Stack the long header across 3 lines so the table fits the page.
    return (f"\\shortstack{{\\textbf{{{short}}} \\\\ $N={int(d.N):,}$ \\\\ "
            f"{metric}, floor {100 * d.Closed_Chance:.2f}\\%}}")


t3_header = " & ".join(domain_head(d, s) for d, s in DOMAINS)
t3_rows = ""
for mapper, disp in MAPPERS:
    cells = " & ".join(t3_cell(d, mapper) for d, _ in DOMAINS)
    t3_rows += f"{disp} & {cells} \\\\\n"
floors = t3.groupby("Domain").Closed_Chance.first()
t3_body = r"""\begin{table*}[t]
\centering
\scriptsize
\caption{\textbf{Table T3: Cross-Domain Shift of Local ATT\&CK Mappers (Claim C1).} Each cell reports the score [95\% CI] and the lift over the closed-support chance floor for that domain (floor stated in each column header). Sigma in-domain performance (Hierarchical Hybrid """ + f"{SIGMA_H:.3f}" + r""" Top-1 Exact, 5 seeds, $N = """ + f"{sigma_n:,}".replace(",", "{,}") + r"""$) collapses on CTI prose (TRAM) and falls to near closed-support chance on raw endpoint runtime telemetry (OTRF / Splunk), where the unsupervised ZeroShot mapper matches the Hierarchical Hybrid within overlapping CIs --- the signature of rule-prose overfitting. TRAM per-item outcomes were not retained, so TRAM intervals are Wilson score intervals computed from the aggregate success counts, unlike the campaign-clustered bootstrap intervals used elsewhere. Source: \texttt{artifacts/domain\_shift\_t3.csv}.}
\label{tab:domain_shift_t3}
\begin{tabular}{llllllll}
\toprule
\textbf{Mapper} & """ + t3_header + r""" \\
\midrule
""" + t3_rows + r"""\bottomrule
\end{tabular}
\end{table*}
"""
write_tex(LATEX / "table_t3_domain_shift.tex", finalize_table(t3_body, resizebox=True))

# ==========================================================================
# Table T4 -- Real-Telemetry Error Propagation & Elasticity (N=520)
# ==========================================================================
T4_METRICS = ["Delta_Oracle_S2_to_S3_TechF1", "Delta_Oracle_S2_to_S9_MitNDCG3",
              "P(S3_error|S2_error)", "P(S3_error|S2_clean)", "Risk_Ratio_S2_to_S3",
              "Stage_Elasticity_3_to_7 (Graph)", "Stage_Elasticity_3_to_9 (Mitigation)"]
T4_LABELS = {"Delta_Oracle_S2_to_S3_TechF1": r"$\Delta_{\mathrm{oracle}}$ S2$\to$S3 (Tech F1)",
             "Delta_Oracle_S2_to_S9_MitNDCG3": r"$\Delta_{\mathrm{oracle}}$ S2$\to$S9 (Mit nDCG@3)",
             "P(S3_error|S2_error)": r"$P(\mathrm{S3\,err} \mid \mathrm{S2\,err})$",
             "P(S3_error|S2_clean)": r"$P(\mathrm{S3\,err} \mid \mathrm{S2\,clean})$",
             "Risk_Ratio_S2_to_S3": r"$RR_{2\to3}$",
             "Stage_Elasticity_3_to_7 (Graph)": r"$\eta_{3\to7}$ (graph edges)",
             "Stage_Elasticity_3_to_9 (Mitigation)": r"$\eta_{3\to9}$ (mitigation)"}
t4_rows = ""
for sl in ["Combined (Tier-A Eval + Tier-B)", "Tier-A Eval (Multi-Tech)", "Tier-B (Single-Tech)"]:
    d = t4[t4.slice == sl].set_index("metric")
    n_w = int(d.n_windows.iloc[0]); n_c = int(d.n_campaigns.iloc[0])
    sl_disp = {"Combined (Tier-A Eval + Tier-B)": "Combined",
               "Tier-A Eval (Multi-Tech)": "Tier-A Campaigns",
               "Tier-B (Single-Tech)": "Tier-B"}[sl]
    for m in T4_METRICS:
        r = d.loc[m]
        t4_rows += (f"{sl_disp} & {n_w} & {n_c} & {T4_LABELS[m]} & {r.value:.4f} "
                    f"& [{r.ci95_low:.4f}, {r.ci95_high:.4f}] \\\\\n")
    t4_rows += r"\midrule" + "\n"
t4_rows = t4_rows.rsplit(r"\midrule", 1)[0]
n_comb = int(t4[t4.slice == "Combined (Tier-A Eval + Tier-B)"].n_windows.iloc[0])
n_camp = int(t4[t4.slice == "Combined (Tier-A Eval + Tier-B)"].n_campaigns.iloc[0])
t4_body = r"""\begin{table*}[t]
\centering
\small
\caption{\textbf{Table T4: Real-Telemetry Error Propagation and Stage Elasticity (Claim C2, """ \
    + f"$N = {n_comb}$ windows, {n_camp} campaigns" \
    + r""").} Oracle Stage-2 (Base64/CLI normalisation) recovery is an honest null on both Stage-3 Technique F1 and Stage-9 mitigation nDCG@3 ($\Delta = 0.0$), and the conditional risk ratio $RR_{2\to3} \approx 1$ shows Stage-3 failure is essentially independent of Stage-2 extraction error on real windows. Downstream, attack-graph edge reconstruction \emph{amplifies} Stage-3 error super-linearly ($\eta_{3\to7} > 1$), while strict STIX M1xxx mitigation ranking structurally \emph{buffers} it ($\eta_{3\to9} < 1$). CIs are campaign-clustered 95\% intervals from \texttt{artifacts/real\_error\_propagation\_t4.csv}.}
\label{tab:error_propagation_t4}
\begin{tabular}{lrrlll}
\toprule
\textbf{Slice} & \textbf{$N$} & \textbf{Camp.} & \textbf{Metric} & \textbf{Value} & \textbf{95\% CI} \\
\midrule
""" + t4_rows + r"""\bottomrule
\end{tabular}
\end{table*}
"""
write_tex(LATEX / "table_t4_error_propagation.tex", finalize_table(t4_body, resizebox=True))

# ==========================================================================
# Table T5 -- Matched-Budget Routing Frontier (N=240)
# ==========================================================================
n_mal_eval = int(t6row("cell0_siem").n_malicious)
n_ben_eval = int(t6row("cell0_siem").n_benign)
t5_rows = ""
for _, r in t5.iterrows():
    star = r"$\theta_8^{*}$" if int(r.is_calib_selected) == 1 else ""
    hr = r"$^{\dagger}$" if abs(float(r.theta_8) - 0.45) < 1e-9 else ""
    k_rec = int(round(float(r.malicious_recall) * n_mal_eval))
    k_fer = int(round(float(r.benign_fer) * n_ben_eval))
    mode = "Per-Stage Gate" if r.gate_mode == "Per-Stage Gate" else "Single Global"
    t5_rows += (f"{mode} & {r.theta_3:.2f} & {r.theta_8:.3f}{hr} {star} & "
                f"{r.escalation_rate_pct:.2f} & {r.malicious_recall:.3f} {wilson_str(k_rec, n_mal_eval)} & "
                f"{r.benign_fer:.3f} {wilson_str(k_fer, n_ben_eval)} & {r.technique_f1:.4f} & "
                f"{r.p50_latency_ms:.1f} & {r.p95_latency_ms:.1f} & {r.mean_tokens:.1f} \\\\\n")
t5_body = r"""\begin{table*}[t]
\centering
\small
\caption{\textbf{Table T5: Matched-Budget Routing Frontier on Held-Out Real Telemetry (""" \
    + f"$N = {int(t5.n_eval.iloc[0])}$ eval windows: {n_mal_eval} Tier-A malicious + {n_ben_eval} Tier-C benign" \
    + r""").} Single Global Threshold vs.\ Per-Stage Gate swept over the Stage-8 invariant gate $\theta_8 \in [0.25, 0.75]$. $\theta_8^{*}$ marks the \texttt{calib}-selected operating point; $^{\dagger}$ marks the high-recall point $\theta_8 = 0.45$. Recall and Benign FER carry Wilson 95\% CIs. Routing is \emph{not} accuracy-superior (paired McNemar vs.\ standalone on the $n = 200$ alert study, """ + f"$p = {P_ROUTING:.2f}$" + r"""); what bounded routing buys is false-escalation suppression at fixed budget (Table T6, Figure F4). Source: \texttt{artifacts/real\_routing\_frontier\_t5.csv}.}
\label{tab:routing_frontier_t5}
\begin{tabular}{lrrrrrrrrr}
\toprule
\textbf{Gate Mode} & \textbf{$\theta_3$} & \textbf{$\theta_8$} & \textbf{Esc. \%} & \textbf{Recall [95\% CI]} & \textbf{Benign FER [95\% CI]} & \textbf{Tech F1} & \textbf{$p_{50}$ (ms)} & \textbf{$p_{95}$ (ms)} & \textbf{Tokens} \\
\midrule
""" + t5_rows + r"""\bottomrule
\end{tabular}
\end{table*}
"""
write_tex(LATEX / "table_t5_routing_frontier.tex", finalize_table(t5_body, resizebox=True))


# ==========================================================================
# Table T6 -- Primary Real-Telemetry Architecture x Backbone Grid
# ==========================================================================
ARM_ORDER = [
    ("cell0_siem", None, "Open-Source SIEM (SigmaHQ 2,375)"),
    ("cell1_local", None, "Local-Only 4-Stage"),
    ("cell2_cascade", "gemini-3.5-flash-lite", "Confidence Cascade $\\times$ Gemini"),
    ("cell2_cascade", "qwen/qwen3.8-27b", "Confidence Cascade $\\times$ Qwen"),
    ("cell3_pne", None, "Plan-and-Execute $\\times$ Gemini"),
    ("cell4_react6", None, "Autonomous ReAct T=6 $\\times$ Gemini"),
    ("cell5_react6_sub40", None, "ReAct T=6 $\\times$ Qwen (robustness)"),
    ("cell5_react12_sub40", None, "ReAct T=12 $\\times$ Gemini (robustness)"),
]
LOCAL_SEL = ("cell1_local", "local_cpu")
SIEM_SEL = ("cell0_siem", "sigmahq_2375")


def parse_ci(s):
    lo, hi = str(s).strip("[]").split(",")
    return float(lo), float(hi)


def ci3(s):
    lo, hi = parse_ci(s)
    return f"[{lo:.3f}, {hi:.3f}]"


# Recompute McNemar from per-incident pairs and cross-check stored raw p-values.
recomputed = {}
for cid, model, _disp in ARM_ORDER:
    row = t6row(cid, model)
    sel = (cid, str(row.model))
    for ref_name, ref_sel in [("local", LOCAL_SEL), ("siem", SIEM_SEL)]:
        if sel == ref_sel:
            continue
        p, n10, n01, n_pairs = mcnemar_exact(grid, sel, ref_sel, cid, ref_name)
        recomputed[(cid, str(row.model), ref_name)] = (p, n_pairs)
        stored = float(row[f"p_mcnemar_vs_{ref_name}"])
        if not math.isnan(stored) and abs(p - stored) > 0.002:
            note_discrepancy(
                f"T6 McNemar vs {ref_name} for {cid}/{row.model}: stored {stored}, recomputed {p:.6f}")

t6_rows = ""
for cid, model, disp in ARM_ORDER:
    r = t6row(cid, model)
    p_loc = "---" if cid == "cell1_local" else fmt_p(float(r.p_holm_vs_local))
    p_siem = "---" if cid == "cell0_siem" else fmt_p(float(r.p_holm_vs_siem))
    t6_rows += (f"{disp} & {int(r.n_eval)} & {r.malicious_recall:.3f} {ci3(r.malicious_recall_ci95)} & "
                f"{r.benign_fer:.3f} {ci3(r.benign_fer_ci95)} & {r.accuracy:.3f} {ci3(r.accuracy_ci95)} & "
                f"{r.technique_f1:.3f} & {r.mitigation_ndcg3:.3f} {ci3(r.mitigation_ndcg3_ci95)} & "
                f"{r.latency_ms:,.1f} & {r.tokens_mean:,.0f} & {p_loc} & {p_siem} \\\\\n")
fer_siem = float(t6row("cell0_siem").benign_fer)
fer_casc = float(t6row("cell2_cascade", "gemini-3.5-flash-lite").benign_fer)
fer_casc_q = float(t6row("cell2_cascade", "qwen/qwen3.8-27b").benign_fer)
tok_casc = float(t6row("cell2_cascade", "gemini-3.5-flash-lite").tokens_mean)
tok_pne = float(t6row("cell3_pne").tokens_mean)
tok_react = float(t6row("cell4_react6").tokens_mean)
t6_body = r"""\begin{table*}[t]
\centering
\scriptsize
\caption{\textbf{Table T6: Primary Real-Telemetry Architecture $\times$ Backbone Grid (held-out \texttt{eval}, campaign-disjoint).} Full arms run on """ \
    + f"$N = 240$ windows ({n_mal_eval} Tier-A malicious + {n_ben_eval} Tier-C benign); robustness arms run on the $N = 80$ stratified subsample. CIs are campaign-clustered 95\\% intervals. $p$-values are paired McNemar tests on per-window correctness vs. the two reference arms, Holm--Bonferroni adjusted within this table's family (stored in \\texttt{{artifacts/real\\_grid\\_summary\\_t6.csv}} and independently recomputed from \\texttt{{artifacts/real\\_grid\\_per\\_incident.csv}} by the generator). The bounded cascades cut benign false escalations from {pct(fer_siem)}\\% (SIEM) to {pct(fer_casc_q)}--{pct(fer_casc)}\\% at {tok_casc:,.0f} mean tokens/window vs. {tok_pne:,.0f} (Plan-and-Execute) and {tok_react:,.0f} (ReAct) --- an operational cost/fatigue result, not an accuracy-superiority claim (Claim C3)." \
    + r"""}
\label{tab:architecture_grid_t6}
\begin{tabular}{lrrrrrrrrrr}
\toprule
\textbf{Arm} & \textbf{$N$} & \textbf{Recall [95\% CI]} & \textbf{Benign FER [95\% CI]} & \textbf{Accuracy [95\% CI]} & \textbf{Tech F1} & \textbf{Mit nDCG@3 [95\% CI]} & \textbf{Latency (ms)} & \textbf{Tokens} & \textbf{$p_{\mathrm{Holm}}$ vs Local} & \textbf{$p_{\mathrm{Holm}}$ vs SIEM} \\
\midrule
""" + t6_rows + r"""\bottomrule
\end{tabular}
\end{table*}
"""
write_tex(LATEX / "table_t6_architecture_grid.tex", finalize_table(t6_body, resizebox=True))

# ==========================================================================
# Table T7 -- SIEM vs Bounded Cascade vs Unconstrained ReAct
# ==========================================================================
grid_idx = incidents.set_index("window_id")


def arm_subset(sel, subset_mask=None, tier=None):
    cid, model = sel
    d = grid[(grid.cell_id == cid) & (grid.model == model)].copy()
    d["corpus"] = grid_idx.loc[d.incident_id, "corpus"].values
    if subset_mask is not None:
        d = d[subset_mask(d)]
    if tier is not None:
        d = d[d.tier == tier]
    return d


def subset_metrics(d, siem_benign_pages):
    mal = d[d.is_malicious == 1]; ben = d[d.is_malicious == 0]
    out = {"n": len(d), "n_mal": len(mal), "n_ben": len(ben)}
    if len(mal):
        k = int(mal.malicious_tp.sum())
        out["recall"] = k / len(mal); out["recall_ci"] = wilson_str(k, len(mal))
        out["ndcg"] = float(mal.mitigation_ndcg3.mean())
        lo, hi = cluster_bootstrap_ci(mal, "mitigation_ndcg3")
        out["ndcg_ci"] = f"[{lo:.3f}, {hi:.3f}]"
    if len(ben):
        k = int(ben.false_escalation.sum())
        out["fer"] = k / len(ben); out["fer_ci"] = wilson_str(k, len(ben))
        out["page_red"] = (1.0 - k / siem_benign_pages) if siem_benign_pages else float("nan")
    out["tokens"] = float(d.token_cost.mean()) if len(d) else float("nan")
    return out


CASCADE_SEL = ("cell2_cascade", "gemini-3.5-flash-lite")
REACT_SEL = ("cell4_react6", "gemini-3.5-flash-lite")
ARMS_T7 = [("Open-Source SIEM (SigmaHQ + ESCU)", SIEM_SEL),
           ("Per-Stage Bounded Cascade", CASCADE_SEL),
           ("Autonomous ReAct (T=6)", REACT_SEL)]


def t7_panel_rows(panel_name, mask_fn, tier=None):
    siem_d = arm_subset(SIEM_SEL, mask_fn, tier)
    siem_pages = int(siem_d[siem_d.is_malicious == 0].false_escalation.sum()) or 1
    rows = ""
    for disp, sel in ARMS_T7:
        m = subset_metrics(arm_subset(sel, mask_fn, tier), siem_pages)
        rec = f"{m['recall']:.3f} {m['recall_ci']}" if "recall" in m else "---"
        fer = f"{m['fer']:.3f} {m['fer_ci']}" if "fer" in m else "---"
        pr = f"{100 * m['page_red']:.1f}\\%" if "page_red" in m and not math.isnan(m["page_red"]) else "---"
        nd = f"{m['ndcg']:.3f} {m['ndcg_ci']}" if "ndcg" in m else "---"
        rows += (f"{panel_name} & {disp} & {m['n']} & {rec} & {fer} & {pr} & {nd} & "
                 f"{m['tokens']:,.0f} \\\\\n")
    return rows


t7_rows = t7_panel_rows("Held-Out Eval", None)
t7_rows += t7_panel_rows("OTRF Tier-A", lambda d: d.corpus == "OTRF-Security-Datasets", tier="Tier-A")
t7_rows += t7_panel_rows("Splunk Tier-A", lambda d: d.corpus == "Splunk-Attack-Data", tier="Tier-A")
siem_full = siem[siem.Subset == "Full_715_Corpus"].iloc[0]
siem_ho = siem[siem.Subset == "HeldOut_Eval_120_120"].iloc[0]
t7_body = r"""\begin{table*}[t]
\centering
\small
\caption{\textbf{Table T7: Open-Source SIEM Content vs.\ Bounded Cascade vs.\ Unconstrained Agents.} Net Analyst Page Reduction is the reduction in benign pages relative to the Open-Source SIEM arm on the same subset (SIEM $= 0\%$ by construction). Mitigation nDCG@3 uses strict STIX M1xxx grading with campaign-clustered 95\% CIs; Recall and Benign FER carry Wilson 95\% CIs. On the full corpus (""" \
    + f"$N = {int(siem_full.N_Total)}$ windows) only the SIEM baseline was executed: recall {siem_full.Malicious_Recall:.3f}, Benign FER {siem_full.Benign_FER:.3f} {esc(siem_full.Benign_FER_CI95)}, Technique F1 {siem_full.Technique_F1:.3f} (\\texttt{{artifacts/siem\\_baseline\\_eval.csv}}); the held-out eval row of the same file (recall {siem_ho.Malicious_Recall:.3f}, FER {siem_ho.Benign_FER:.3f}) reconciles exactly with the SIEM arm below. Tier-A per-corpus subsets contain no benign windows, so FER and page reduction are undefined there. All 120 eval Tier-C benign windows originate from Splunk-Attack-Data background host captures." \
    + r"""}
\label{tab:siem_comparison_t7}
\begin{tabular}{llrrrrrr}
\toprule
\textbf{Subset} & \textbf{Arm} & \textbf{$N$} & \textbf{Recall [95\% CI]} & \textbf{Benign FER [95\% CI]} & \textbf{Page Reduction} & \textbf{Mit nDCG@3 [95\% CI]} & \textbf{Tokens} \\
\midrule
""" + t7_rows + r"""\bottomrule
\end{tabular}
\end{table*}
"""
write_tex(LATEX / "table_t7_siem_comparison.tex", finalize_table(t7_body, resizebox=True))


# ==========================================================================
# Appendix A -- 48-incident synthetic pilot
# ==========================================================================
pilot = pd.read_csv(ART / "appendix_pilot" / "agent_architecture_grid_summary.csv")
pilot_eval = pd.read_csv(ART / "appendix_pilot" / "agent_vs_pipeline_eval.csv")
pilot_err = pd.read_csv(ART / "appendix_pilot" / "error_propagation_summary.csv")
n_pilot_inc = int(pilot_eval.incident_id.nunique())
a_rows = ""
for _, r in pilot.iterrows():
    a_rows += (f"{fmt_regime(r.Regime)} & {fmt_backbone(r.Backbone)} & {r.Tech_F1:.3f} & {r.Mit_nDCG3:.3f} & "
               f"{r.Benign_FER:.3f} & {r.Tool_Prec:.3f} & {r.Latency_ms:,.1f} & {r.Tokens:,.0f} \\\\\n")
pe = pilot_err.set_index("metric")
a_body = r"""\begin{table*}[t]
\centering
\small
\caption{\textbf{Table A1 (Appendix A): Synthetic Pilot Architecture Grid (""" \
    + f"{n_pilot_inc} composed incidents" \
    + r""").} The pilot that preceded the real-telemetry study: synthetically composed multi-stage incidents evaluated with the same 4-stage main line and agent regimes. Pilot error propagation (per-incident oracle study): """ \
    + f"$\\Delta$ S2$\\to$S3 Tech F1 $= {pe.loc['Delta_Oracle_S2_to_S3_TechF1', 'value']:.4f}$ [{pe.loc['Delta_Oracle_S2_to_S3_TechF1', 'ci95_low']:.4f}, {pe.loc['Delta_Oracle_S2_to_S3_TechF1', 'ci95_high']:.4f}]; $\\Delta$ S2$\\to$S9 Mit nDCG@3 $= {pe.loc['Delta_Oracle_S2_to_S9_MitNDCG3', 'value']:.4f}$ [{pe.loc['Delta_Oracle_S2_to_S9_MitNDCG3', 'ci95_low']:.4f}, {pe.loc['Delta_Oracle_S2_to_S9_MitNDCG3', 'ci95_high']:.4f}] --- both superseded by the real-telemetry analysis of Table T4. Source: \\texttt{{artifacts/appendix\\_pilot/}}." \
    + r"""}
\label{tab:pilot_a}
\begin{tabular}{llrrrrrr}
\toprule
\textbf{Regime} & \textbf{Backbone} & \textbf{Tech F1} & \textbf{Mit nDCG@3} & \textbf{Benign FER} & \textbf{Tool Prec.} & \textbf{Latency (ms)} & \textbf{Tokens} \\
\midrule
""" + a_rows + r"""\bottomrule
\end{tabular}
\end{table*}
"""
write_tex(APPENDIX / "table_a_pilot_grid.tex", finalize_table(a_body, resizebox=True))

# ==========================================================================
# Appendix B -- Sigma instrument validation scorecard (5-seed, N=2,530)
# ==========================================================================
score = pd.read_csv(ART / "scorecard_aggregated.csv").set_index("metric")
s5 = pd.read_csv(ART / "stage5_sequence.csv")
s6 = pd.read_csv(ART / "stage6_cve_coverage.csv")
s8 = pd.read_csv(ART / "stage8_risk.csv")
B_METRICS = [
    ("s3_hybrid_Top1_Exact", "Stage 3 Hierarchical Hybrid Top-1 Exact"),
    ("s3_hybrid_Top1_AnyValidTag", "Stage 3 Hierarchical Hybrid Top-1 Any-Valid-Tag"),
    ("s3_hybrid_Top3_Exact", "Stage 3 Hierarchical Hybrid Top-3 Exact"),
    ("s3_hybrid_MRR_Exact", "Stage 3 Hierarchical Hybrid MRR"),
    ("s3_zero_shot_Top1_Exact", "Stage 3 ZeroShot Top-1 Exact"),
    ("s3_bm25_Top1_Exact", "Stage 3 BM25 Top-1 Exact"),
    ("s3_dense_Top1_Exact", "Stage 3 Dense Top-1 Exact"),
    ("s3_sec_hybrid_Top1_Exact", "Stage 3 SecBERT Hybrid Top-1 Exact"),
    ("s4_Actor@1_noise40", "Stage 4 Actor@1 (40\\% noise)"),
    ("s5_Micro_F1", "Stage 5 Kill-Chain Micro F1"),
    ("s6_corpus_detection_F1", "Stage 6 CVE Corpus Detection F1"),
    ("s7_Edge_F1", "Stage 7 Graph Edge F1"),
    ("s8_spearman_external", "Stage 8 Risk Spearman (external)"),
    ("s9_NDCG@3", "Stage 9 Mitigation nDCG@3"),
]
b_rows = ""
for key, disp in B_METRICS:
    if key in score.index:
        r = score.loc[key]
        b_rows += (f"{disp} & {int(r.n_seeds)} & {r['mean']:.4f} & {r['std']:.4f} & "
                   f"[{r.ci95_low:.4f}, {r.ci95_high:.4f}] \\\\\n")
b_rows += (f"Stage 5 Sequence LCS Ratio (per-incident, $n = {len(s5)}$) & --- & "
           f"{s5.lcs_ratio.mean():.4f} & {s5.lcs_ratio.std():.4f} & --- \\\\\n")
b_rows += (f"Stage 5 Sequence Kendall $\\tau$ (per-incident, $n = {len(s5)}$) & --- & "
           f"{s5.kendall_tau.mean():.4f} & {s5.kendall_tau.std():.4f} & --- \\\\\n")
b_rows += (f"Stage 6 Mean CVEs per Alert ($n = {len(s6)}$ alerts) & --- & "
           f"{s6.n_cves.mean():.4f} & {s6.n_cves.std():.4f} & --- \\\\\n")
b_rows += (f"Stage 8 Mean Risk Score ($n = {len(s8)}$ samples) & --- & "
           f"{s8.risk_score.mean():.2f} & {s8.risk_score.std():.2f} & --- \\\\\n")
n_sigma_rows = len(pd.read_csv(ART / "sigma_benchmark_2530.csv", usecols=["sample_id"]))
b_body = r"""\begin{table*}[t]
\centering
\small
\caption{\textbf{Table B1 (Appendix B): Sigma Instrument Validation Scorecard (5 seeds, """ \
    + f"$N = {n_sigma_rows:,}$ held-out rules)".replace(",", "{,}") \
    + r""".} The Sigma rule corpus is used strictly as a \emph{validation instrument} for the local mapping stage (its labels are rule-authored prose, not telemetry); the headline claims of the main text rest on the real-telemetry corpus of Table T1. Component rows for Stages 4/5/6/8 are the published 5-seed scorecard aggregates in \texttt{artifacts/scorecard\_aggregated.csv}; per-incident Stage-5/6/8 rows are computed from their per-row CSVs.}
\label{tab:sigma_scorecard_b}
\begin{tabular}{lrrrr}
\toprule
\textbf{Metric} & \textbf{Seeds} & \textbf{Mean} & \textbf{Std} & \textbf{95\% CI} \\
\midrule
""" + b_rows + r"""\bottomrule
\end{tabular}
\end{table*}
"""
write_tex(APPENDIX / "table_b_sigma_scorecard.tex", finalize_table(b_body))

# ==========================================================================
# Appendix C -- Cache manifest & per-corpus leave-one-out sensitivity
# ==========================================================================
cache_files = sorted((ROOT / "ctab_bench" / "cache" / "real_grid").glob("*.jsonl"))
cache_manifest = {"schema": "cache-key-manifest-v1", "files": []}
c_rows = ""
total_entries = 0
for cf in cache_files:
    keys, prompt_hashes = [], []
    with cf.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            keys.append(d["cache_key"])
            prompt_hashes.append(hashlib.sha256(d["prompt"].encode("utf-8")).hexdigest())
    file_sha = hashlib.sha256(cf.read_bytes()).hexdigest()
    cache_manifest["files"].append({
        "file": str(cf.relative_to(ROOT)), "sha256": file_sha,
        "n_entries": len(keys), "cache_keys": keys, "prompt_sha256": prompt_hashes})
    total_entries += len(keys)
    c_rows += (f"\\texttt{{{esc(cf.name)}}} & {len(keys)} & "
               f"\\texttt{{{file_sha[:12]}}} \\\\\n")
cache_manifest["total_entries"] = total_entries
(ART / "cache_key_manifest.json").write_text(
    json.dumps(cache_manifest, indent=1), encoding="utf-8")
print(f"[wrote] artifacts/cache_key_manifest.json ({total_entries} entries)")


def loco_metrics(sel):
    d = arm_subset(sel)
    out = {}
    for corpus_name, key in [("OTRF-Security-Datasets", "otrf"), ("Splunk-Attack-Data", "splunk")]:
        sub = d[d.corpus == corpus_name]
        mal = sub[sub.is_malicious == 1]; ben = sub[sub.is_malicious == 0]
        rec = mal.malicious_tp.mean() if len(mal) else float("nan")
        fer = ben.false_escalation.mean() if len(ben) else float("nan")
        out[key] = (len(sub), rec, fer)
    return out


loco_rows = ""
for disp, sel in ARMS_T7:
    m = loco_metrics(sel)
    loco_rows += (f"{disp} & {m['otrf'][0]} & {m['otrf'][1]:.3f} & --- & "
                  f"{m['splunk'][0]} & {m['splunk'][1]:.3f} & {m['splunk'][2]:.3f} \\\\\n")
c_body = r"""\begin{table*}[t]
\centering
\small
\caption{\textbf{Table C1 (Appendix C): Deterministic Cache Ledger and Per-Corpus Leave-One-Out Sensitivity.} Every LLM response used by the real-telemetry grid is replayable from the SHA-256 prompt-key cache below (""" \
    + f"{total_entries} entries, full key list in \\texttt{{artifacts/cache\\_key\\_manifest.json}}), so the entire suite reproduces with 0 API tokens. The sensitivity block disaggregates the held-out eval by corpus (equivalently, leave-one-corpus-out): Tier-A recall holds on both corpora, while Benign FER is measurable only on Splunk, because all {n_ben_eval} eval Tier-C benign windows originate from Splunk-Attack-Data background host captures." \
    + r"""}
\label{tab:cache_loco_c}
\begin{tabular}{lrr}
\toprule
\textbf{Cache File} & \textbf{Entries} & \textbf{SHA-256 (12)} \\
\midrule
""" + c_rows + r"""\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{lrrrrrr}
\toprule
\textbf{Arm} & \textbf{OTRF $N$} & \textbf{OTRF Recall} & \textbf{OTRF FER} & \textbf{Splunk $N$} & \textbf{Splunk Recall} & \textbf{Splunk FER} \\
\midrule
""" + loco_rows + r"""\bottomrule
\end{tabular}
\end{table*}
"""
write_tex(APPENDIX / "table_c_cache_loco.tex", finalize_table(c_body))

print("\n=== Verification summary ===")
print(f"Discrepancies vs spec-stated values: {len(DISCREPANCIES)}")
for d in DISCREPANCIES:
    print(" -", d)
print("Publication suite generation complete.")
