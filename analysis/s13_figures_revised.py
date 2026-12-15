# Revised report figures. File names follow the report order: fig1 votes, fig2 Cell 8 (from s11), fig3 IRR forest,
# fig4 ROC, fig5 aligned pooled effects by category, fig6 arousal curve (from s10). Run after s10 and s11.
import shutil, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; from matplotlib.ticker import NullFormatter
import statsmodels.formula.api as smf
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
R = "outputs/revision"
C = {"All_Beauty": "#257de0", "Electronics": "#f47230"}; LAB = {"All_Beauty": "Beauty", "Electronics": "Electronics"}
SUB = "#666666"; GRID = "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})
def grid(a, axis="y"): a.grid(axis=axis, color=GRID, lw=0.8); a.set_axisbelow(True)
shutil.copy("outputs/fig1_vote_distribution.png", f"{R}/fig1_vote_distribution.png")  # unchanged: full 20,000-review samples

# Fig 3: separate NB IRRs (primary specification), renamed text variables
LBL = {"log_length_z": "Review length (log, +1 SD)", "extremity": "Extremity (+1 step; no trust cue)", "negative": "Negative review (1–2★)",
       "verified": "Verified purchase (3★ review)", "has_image": "Has image (3★ review)", "age_years_z": "Review age (+1 SD)", "sentiment_z": "Sentiment (+1 SD)",
       "arousal_z": "Arousal, linear term (+1 SD)", "I(arousal_z ** 2)": "Arousal² term", "contrast_marker": "Contrast marker present",
       "purchase_advice": "Explicit purchase advice", "absolutist_rate_z": "Absolutist-word rate (+1 SD)", "verified:extremity": "Verified × extremity",
       "has_image:extremity": "Image × extremity"}
fig, a = plt.subplots(figsize=(8.5, 6.5)); keys = list(LBL)[::-1]; y = np.arange(len(keys))
for i, c in enumerate(C):
    t = pd.read_csv(f"{R}/{c}_primary_nb_irr.csv", index_col=0).loc[keys]; yy = y + (i - 0.5) * 0.32; sig = (t.p < 0.05).values
    a.hlines(yy, t.CI_low, t.CI_high, color=C[c], lw=2)
    a.scatter(t.IRR[sig], yy[sig], s=46, color=C[c], zorder=3, edgecolor="white", linewidth=1.5, label=LAB[c] + " (filled: p<.05)")
    a.scatter(t.IRR[~sig], yy[~sig], s=46, facecolor="white", edgecolor=C[c], linewidth=1.8, zorder=3)
a.axvline(1, color=SUB, lw=1, ls="--"); a.set_xscale("log"); a.set_xticks([0.5, 0.75, 1, 1.5, 2, 3, 4]); a.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3", "4"])
a.xaxis.set_minor_formatter(NullFormatter()); a.set_yticks(y, [LBL[k] for k in keys]); grid(a, "x")
a.set_xlabel("Incidence rate ratio, 95% CI (log scale)"); a.set_title("Separate Negative Binomial models, SEs clustered by product")
a.legend(loc="upper center", bbox_to_anchor=(0.4, -0.09), ncol=2, fontsize=8.5)
fig.tight_layout(); fig.savefig(f"{R}/fig3_irr_forest.png", dpi=200); plt.close()

# Fig 4: ROC, random stratified 70/30 split, train-set scaling, fixed threshold >= 2 votes
CONT = ["log_length", "age_years", "sentiment", "arousal", "absolutist_rate"]
FULL = ("log_length_z + extremity + negative + verified + has_image + age_years_z + sentiment_z + arousal_z + I(arousal_z**2) + verified:extremity + has_image:extremity"
        " + contrast_marker + purchase_advice + absolutist_rate_z")
POST = FULL.replace(" + age_years_z", "")
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
for a, c in zip(ax, C):
    d = pd.read_csv(f"outputs/{c}_features.csv", keep_default_na=False).rename(columns={"two_sided": "contrast_marker", "recommend": "purchase_advice"})
    d["arousal"] = pd.to_numeric(d.arousal, errors="coerce"); d = d.dropna(subset=["arousal"]); d["hh"] = (d.helpful_vote >= 2).astype(int)
    tr, te = train_test_split(d, test_size=0.3, random_state=14, stratify=d.hh); tr, te = tr.copy(), te.copy()
    for v in CONT: m_, s_ = tr[v].mean(), tr[v].std(); tr[v + "_z"] = (tr[v] - m_) / s_; te[v + "_z"] = (te[v] - m_) / s_
    for s, nm, ls in [(FULL, "Full model", "-"), (POST, "Posting-time (no age)", ":"), ("log_length_z", "Length only", "--")]:
        pr = smf.logit("hh ~ " + s, tr).fit(disp=0, maxiter=300).predict(te); fpr, tpr, _ = roc_curve(te.hh, pr)
        a.plot(fpr, tpr, color=C[c], lw=2, ls=ls, label=f"{nm} (AUC {roc_auc_score(te.hh, pr):.3f})")
    a.plot([0, 1], [0, 1], color=GRID, lw=1); a.set_title(LAB[c]); a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
    a.legend(loc="lower right", fontsize=8.5); grid(a, "both")
fig.suptitle("Classifying reviews with ≥2 helpful votes on a random 30% test set", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{R}/fig4_roc.png", dpi=200); plt.close()

# Fig 5: implied IRRs by category from the ALIGNED pooled model; trust cues shown at extremity 0 (3★) and 2 (1★/5★)
e = pd.read_csv(f"{R}/pooled_aligned_effects_by_category.csv"); e["at extremity"] = e["at extremity"].astype(str)
rows = [("log_length_z", "", "Length (+1 SD, pooled scale)"), ("negative", "", "Negative review (1–2★)"), ("sentiment_z", "", "Sentiment (+1 SD)"),
        ("arousal_z", "", "Arousal, linear term (+1 SD)"), ("extremity (no trust cues)", "", "Extremity (+1 step, no trust cue)"),
        ("verified", "0.0", "Verified, 3★"), ("verified", "2.0", "Verified, 1★/5★"), ("has_image", "0.0", "Image, 3★"), ("has_image", "2.0", "Image, 1★/5★")][::-1]
fig, a = plt.subplots(figsize=(8.5, 5.6)); y = np.arange(len(rows))
for i, c in enumerate(["All_Beauty", "Electronics"]):
    sub = [e[(e.term == t) & (e.category == c) & (e["at extremity"].replace("nan", "") .isin([x, x.replace(".0", "")]))].iloc[0] for t, x, _ in rows]
    t = pd.DataFrame(sub); yy = y + (0.5 - i) * 0.32
    a.hlines(yy, t.CI_low, t.CI_high, color=C[c], lw=2); a.scatter(t.IRR, yy, s=50, color=C[c], edgecolor="white", linewidth=1.5, zorder=3, label=LAB[c])
pd_ = [e[(e.term == t)].p_difference.iloc[0] for t, x, _ in rows]
a.set_yticks(y, [lab + ("  *" if p < 0.05 else "") for (_, _, lab), p in zip(rows, pd_)]); a.axvline(1, color=SUB, lw=1, ls="--"); a.set_xscale("log")
a.set_xticks([0.5, 0.75, 1, 1.5, 2, 3, 4]); a.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3", "4"]); a.xaxis.set_minor_formatter(NullFormatter()); grid(a, "x")
a.set_xlabel("Implied IRR with 95% CI, aligned pooled NB model (log scale)"); a.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=2)
a.set_title("Category-specific associations (* category difference p<.05)")
fig.tight_layout(); fig.savefig(f"{R}/fig5_pooled_by_category.png", dpi=200); plt.close()
print("figures written to", R)
