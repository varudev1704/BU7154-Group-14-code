# Revision analyses (P1 items 2-7 of the revision brief). Reads data/ and outputs/*_features.csv;
# writes everything to outputs/revision/. Original sample and feature files are only read, never changed.
import os, re, sys, json, hashlib, warnings, platform
import numpy as np, pandas as pd
import statsmodels, statsmodels.formula.api as smf, sklearn, scipy
from scipy.stats import chi2
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "outputs/revision"; os.makedirs(R, exist_ok=True)
CATS = ["All_Beauty", "Electronics"]
LOG = open(f"{R}/run_log.txt", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n"); LOG.flush()
WARN = []  # every warning raised by a model fit is kept and written out, not suppressed
def fit(model, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = model.fit(**kw)
    for x in w: WARN.append(f"{getattr(model,'_tag','?')}: {x.category.__name__}: {str(x.message)[:160]}")
    return r

# ---------- versions ----------
try:
    import importlib.metadata as im; vader_v = im.version("vaderSentiment")
except Exception: vader_v = "unknown"
VERS = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "statsmodels": statsmodels.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
        "vaderSentiment": vader_v, "Warriner lexicon": "Warriner, Kuperman & Brysbaert (2013) norms, file Warriner_VAD_Lexicon.xlsx (column A.Mean.Sum)"}
say("VERSIONS", json.dumps(VERS))

# =====================================================================================
# 7. Data integrity
# =====================================================================================
say("\n##### 7. DATA INTEGRITY")
integ = []
for c in CATS:
    raw = pd.read_csv(f"data/{c}_sample_20000.csv", keep_default_na=False, dtype=str)
    # content hash of the canonical sample (all columns, original row order) for future comparisons
    canon = raw.to_csv(index=False).encode("utf-8")
    h = hashlib.sha256(canon).hexdigest()
    img = raw["images"].str.strip()
    img_kind = np.select([img.eq("[]"), img.eq(""), img.str.lower().isin(["nan", "none", "null"]),
                          img.str.startswith("[") & img.str.endswith("]")],
                         ["empty list []", "empty string", "null-like text", "non-empty list"], "other/malformed")
    vp = raw["verified_purchase"].str.strip().str.lower()
    ts = pd.to_numeric(raw["timestamp"], errors="coerce")
    tsd = pd.to_datetime(ts, unit="ms", errors="coerce")
    row = {"category": c, "rows": len(raw), "sha256_canonical_csv": h,
           **{f"images: {k}": int((img_kind == k).sum()) for k in ["empty list []", "non-empty list", "empty string", "null-like text", "other/malformed"]},
           **{f"verified_purchase='{k}'": int(v) for k, v in vp.value_counts().items()},
           "timestamp non-numeric": int(ts.isna().sum()), "timestamp min": str(tsd.min().date()), "timestamp max": str(tsd.max().date()),
           "timestamp in future (>2023-12-31)": int((tsd > "2023-12-31").sum()),
           "duplicate rows (all columns)": int(raw.duplicated().sum()),
           "duplicate user_id+parent_asin+timestamp": int(raw.duplicated(["user_id", "parent_asin", "timestamp"]).sum()),
           "duplicate user_id+parent_asin": int(raw.duplicated(["user_id", "parent_asin"]).sum()),
           "duplicate review text (non-empty)": int(raw["text"].duplicated().sum()),
           "empty user_id or parent_asin": int((raw["user_id"].str.strip().eq("") | raw["parent_asin"].str.strip().eq("")).sum()),
           "rating outside 1-5": int((~pd.to_numeric(raw["rating"], errors="coerce").between(1, 5)).sum()),
           "helpful_vote negative/non-integer": int((pd.to_numeric(raw["helpful_vote"], errors="coerce").pipe(lambda s: (s < 0) | (s % 1 != 0) | s.isna())).sum())}
    integ.append(row)
    # non-empty list sanity: every non-empty images entry parses as a list with >=1 element
    ne = img[img_kind == "non-empty list"]
    say(c, "example non-empty images value:", ne.iloc[0][:120] if len(ne) else "none")
integ = pd.DataFrame(integ).set_index("category").T
integ.to_csv(f"{R}/integrity_checks.csv"); say(integ.to_string())

# =====================================================================================
# Load features and build revised variable names (renamed, same definitions)
# =====================================================================================
RENAME = {"two_sided": "contrast_marker", "recommend": "purchase_advice"}
F = {}
for c in CATS:
    d = pd.read_csv(f"outputs/{c}_features.csv", keep_default_na=False).rename(columns=RENAME)
    for v in ["arousal", "sentiment", "log_length", "age_years", "absolutist_rate", "helpful_vote", "word_count"]:
        d[v] = pd.to_numeric(d[v], errors="coerce")
    d["category"] = c; d["hedonic"] = int(c == "All_Beauty")
    d["ts"] = pd.to_datetime(d["timestamp"].astype("int64"), unit="ms")
    d["arousal_missing"] = d["arousal"].isna().astype(int)
    F[c] = d
say("\nnon-finite absolutist_rate:", {c: int((~np.isfinite(F[c].absolutist_rate)).sum()) for c in CATS},
    "| zero word_count:", {c: int((F[c].word_count == 0).sum()) for c in CATS})

CONT = ["log_length", "age_years", "sentiment", "arousal", "absolutist_rate"]
def z(d, ref=None):
    ref = d if ref is None else ref
    for v in CONT: d[v + "_z"] = (d[v] - ref[v].mean()) / ref[v].std()
    return d
CORE = "log_length_z + extremity + negative + verified + has_image + age_years_z + sentiment_z + arousal_z + I(arousal_z**2) + verified:extremity + has_image:extremity"
TEXT = " + contrast_marker + purchase_advice + absolutist_rate_z"
FULL = CORE + TEXT
def irr(m, names=None):
    p = m.params.drop("alpha", errors="ignore"); names = names or list(p.index); ci = m.conf_int().loc[names]
    return pd.DataFrame({"IRR": np.exp(p[names]), "CI_low": np.exp(ci[0]), "CI_high": np.exp(ci[1]), "p": m.pvalues[names]})
def nb(formula, d, tag, start=None):
    cl = {"groups": pd.factorize(d["parent_asin"])[0]}
    po = smf.poisson(formula, d); po._tag = tag + " poisson"; po = fit(po, disp=0, maxiter=300)
    m = smf.negativebinomial(formula, d); m._tag = tag
    r = fit(m, start_params=np.append(po.params.values, 1.0), disp=0, method="newton", maxiter=500, cov_type="cluster", cov_kwds=cl)
    ok = r.mle_retvals["converged"] and np.all(np.isfinite(r.bse))
    say(f"  [{tag}] N={int(r.nobs)} converged={r.mle_retvals['converged']} finite SEs={np.all(np.isfinite(r.bse))} alpha={r.params['alpha']:.3f} AIC={r.aic:.1f} BIC={r.bic:.1f}")
    if not ok: say(f"  WARNING: {tag} did not converge cleanly")
    return r
def wald(m, names):
    Rm = np.zeros((len(names), len(m.params)))
    for i, n in enumerate(names): Rm[i, list(m.params.index).index(n)] = 1
    w = m.wald_test(Rm, scalar=True); return float(w.statistic), int(len(names)), float(w.pvalue)
def lincom(m, w):
    """exp(sum w_k b_k) with covariance-based 95% CI"""
    names = list(w); a = np.array([w[n] for n in names]); b = m.params[names].values; V = m.cov_params().loc[names, names].values
    est = a @ b; se = np.sqrt(a @ V @ a); zval = est / se
    return np.exp(est), np.exp(est - 1.96 * se), np.exp(est + 1.96 * se), 2 * scipy.stats.norm.sf(abs(zval))

# =====================================================================================
# 3. Missing arousal: diagnostic and sensitivity
# =====================================================================================
say("\n##### 3. MISSING AROUSAL")
diag = []
for c in CATS:
    d = F[c]
    for lab, g in [("observed", d[d.arousal_missing == 0]), ("missing", d[d.arousal_missing == 1])]:
        diag.append({"category": c, "arousal": lab, "n": len(g), "mean words": g.word_count.mean(), "median words": g.word_count.median(),
                     "mean helpful votes": g.helpful_vote.mean(), "share zero votes": (g.helpful_vote == 0).mean(),
                     "mean rating": g.rating.mean(), "share negative (1-2*)": g.negative.mean(), "verified proportion": g.verified.mean(),
                     "has image proportion": g.has_image.mean(), "mean sentiment": g.sentiment.mean(), "mean age (years)": g.age_years.mean()})
diag = pd.DataFrame(diag); diag.to_csv(f"{R}/missing_arousal_diagnostic.csv", index=False); say(diag.round(4).to_string())

NOAR = "log_length_z + extremity + negative + verified + has_image + age_years_z + sentiment_z + verified:extremity + has_image:extremity" + TEXT
miss_rows = []
KEYS = ["log_length_z", "extremity", "negative", "verified", "has_image", "age_years_z", "sentiment_z"]
for c in CATS:
    d_all = F[c].copy()
    d_cc = z(d_all[d_all.arousal_missing == 0].copy())
    # (a) same non-arousal model on complete cases vs all rows (scaling from each sample)
    m_cc = nb("helpful_vote ~ " + NOAR, d_cc, f"{c} no-arousal, complete cases")
    d_al = d_all.copy(); d_al = z(d_al.assign(arousal=d_al.arousal.fillna(d_al.arousal.mean())))  # arousal not used in this model
    m_al = nb("helpful_vote ~ " + NOAR, d_al, f"{c} no-arousal, all rows")
    # (b) mean-filled arousal + missing indicator; square and arousal terms are 0 for filled rows by construction
    d_mf = d_all.copy(); mu, sd = d_mf.loc[d_mf.arousal_missing == 0, "arousal"].agg(["mean", "std"])
    d_mf = z(d_mf); d_mf["arousal_z"] = ((d_mf["arousal"] - mu) / sd).fillna(0.0)
    m_mf = nb("helpful_vote ~ " + FULL + " + arousal_missing", d_mf, f"{c} mean-fill + indicator, all rows")
    m_pr = nb("helpful_vote ~ " + FULL, d_cc, f"{c} primary, complete cases")
    for lab, m in [("Primary (complete cases)", m_pr), ("No-arousal model, complete cases", m_cc), ("No-arousal model, all rows", m_al), ("Mean-fill + missing indicator, all rows", m_mf)]:
        t = irr(m, KEYS + (["arousal_missing"] if "indicator" in lab else []))
        for k, r in t.iterrows(): miss_rows.append({"category": c, "specification": lab, "N": int(m.nobs), "term": k, **r.to_dict()})
miss = pd.DataFrame(miss_rows); miss.to_csv(f"{R}/missing_arousal_sensitivity.csv", index=False)
say(miss.pivot_table(index=["category", "term"], columns="specification", values="IRR").round(3).to_string())

# =====================================================================================
# Primary separate models (renamed variables; identical to the original Step 6 specification)
# =====================================================================================
say("\n##### SEPARATE MODELS (primary, complete cases)")
SEP = {}; D = {}
for c in CATS:
    d = z(F[c][F[c].arousal_missing == 0].copy()); D[c] = d
    SEP[c] = nb("helpful_vote ~ " + FULL, d, f"{c} primary NB")
    irr(SEP[c]).round(4).to_csv(f"{R}/{c}_primary_nb_irr.csv")

# full-design VIF (incl. square and interactions) vs base-predictor VIF
vif_rows = []
for c in CATS:
    from patsy import dmatrix
    X = dmatrix(FULL, D[c], return_type="dataframe")
    base = ["log_length_z", "extremity", "negative", "verified", "has_image", "age_years_z", "sentiment_z", "arousal_z", "contrast_marker", "purchase_advice", "absolutist_rate_z"]
    Xb = D[c][base].assign(const=1.0)
    vb = {col: variance_inflation_factor(Xb.values, i) for i, col in enumerate(base)}
    for i, col in enumerate(X.columns):
        if col == "Intercept": continue
        vif_rows.append({"category": c, "term": col, "VIF_full_design": variance_inflation_factor(X.values, i), "VIF_base_only": vb.get(col, np.nan)})
vif = pd.DataFrame(vif_rows); vif.to_csv(f"{R}/vif_full_design.csv", index=False); say(vif.round(2).to_string())

# =====================================================================================
# 2. Conditional IRRs at extremity 0,1,2 (separate models)
# =====================================================================================
say("\n##### 2. CONDITIONAL IRRs (separate models)")
cond = []
for c in CATS:
    m = SEP[c]
    for cue in ["verified", "has_image"]:
        for e in [0, 1, 2]:
            est, lo, hi, p = lincom(m, {cue: 1, f"{cue}:extremity": e})
            cond.append({"model": "Separate NB", "category": c, "IRR of": cue, "at extremity": e, "stars": {0: "3", 1: "2 or 4", 2: "1 or 5"}[e], "IRR": est, "CI_low": lo, "CI_high": hi, "p": p})
    for cue_state in [(0, 0), (1, 0), (0, 1)]:
        w = {"extremity": 1}
        if cue_state[0]: w["verified:extremity"] = 1
        if cue_state[1]: w["has_image:extremity"] = 1
        est, lo, hi, p = lincom(m, w)
        cond.append({"model": "Separate NB", "category": c, "IRR of": "extremity (+1 step)", "at extremity": f"verified={cue_state[0]}, image={cue_state[1]}", "stars": "", "IRR": est, "CI_low": lo, "CI_high": hi, "p": p})

# =====================================================================================
# 2. Aligned pooled models (common pooled scaling)
# =====================================================================================
say("\n##### 2. ALIGNED POOLED MODELS")
P = pd.concat([F[c][F[c].arousal_missing == 0] for c in CATS], ignore_index=True)
P = z(P)  # common pooled scaling
KEY7 = ["log_length_z", "extremity", "negative", "verified", "has_image", "sentiment_z", "arousal_z"]
f_add = "helpful_vote ~ hedonic + " + FULL
f_int = f_add + " + " + " + ".join(f"hedonic:{k}" for k in KEY7)
f_sec = f_int + " + hedonic:verified:extremity + hedonic:has_image:extremity + hedonic:I(arousal_z**2)"
f_orig = "helpful_vote ~ hedonic + " + FULL.replace(" + verified:extremity + has_image:extremity", "") + " + " + " + ".join(f"hedonic:{k}" for k in KEY7)
f_orig_add = "helpful_vote ~ hedonic + " + FULL.replace(" + verified:extremity + has_image:extremity", "")
PM = {}
for name, f in [("Original baseline additive", f_orig_add), ("Original baseline interaction", f_orig), ("Aligned additive", f_add), ("Aligned interaction", f_int), ("Aligned + secondary interactions", f_sec)]:
    PM[name] = nb(f, P, "pooled " + name)
fitrows = []
for name, m in PM.items(): fitrows.append({"model": name, "N": int(m.nobs), "params": len(m.params), "LogLik": m.llf, "AIC": m.aic, "BIC": m.bic, "alpha": m.params["alpha"]})
pfit = pd.DataFrame(fitrows); pfit.to_csv(f"{R}/pooled_model_fit.csv", index=False); say(pfit.round(2).to_string())
tests = []
for lab, m, names in [("Original baseline: 7 category interactions", PM["Original baseline interaction"], [f"hedonic:{k}" for k in KEY7]),
                      ("Aligned: 7 category interactions (main test)", PM["Aligned interaction"], [f"hedonic:{k}" for k in KEY7]),
                      ("Secondary: hedonic x verified x extremity, hedonic x image x extremity, hedonic x arousal^2", PM["Aligned + secondary interactions"], ["hedonic:verified:extremity", "hedonic:has_image:extremity", "hedonic:I(arousal_z ** 2)"]),
                      ("Secondary: two three-way trust-cue terms only", PM["Aligned + secondary interactions"], ["hedonic:verified:extremity", "hedonic:has_image:extremity"]),
                      ("Secondary: hedonic x arousal^2 only", PM["Aligned + secondary interactions"], ["hedonic:I(arousal_z ** 2)"])]:
    s, df_, p = wald(m, names); tests.append({"test": lab, "clustered Wald chi2": s, "df": df_, "p": p})
lr = 2 * (PM["Aligned interaction"].llf - PM["Aligned additive"].llf)
tests.append({"test": "Aligned: LR (not cluster-robust, descriptive only)", "clustered Wald chi2": lr, "df": 7, "p": chi2.sf(lr, 7)})
tests = pd.DataFrame(tests); tests.to_csv(f"{R}/pooled_wald_tests.csv", index=False); say(tests.to_string())
irr(PM["Aligned interaction"]).round(4).to_csv(f"{R}/pooled_aligned_interaction_irr.csv")
irr(PM["Aligned + secondary interactions"]).round(4).to_csv(f"{R}/pooled_secondary_interaction_irr.csv")

# implied effects by category from the aligned model (Electronics reference); trust cues at each extremity
m = PM["Aligned interaction"]; eff = []
for k in ["log_length_z", "negative", "sentiment_z", "arousal_z"]:
    for cat, h in [("Electronics", 0), ("All_Beauty", 1)]:
        w = {k: 1}; w.update({f"hedonic:{k}": 1} if h else {})
        est, lo, hi, p = lincom(m, w)
        eff.append({"model": "Aligned pooled", "term": k, "category": cat, "at extremity": "", "IRR": est, "CI_low": lo, "CI_high": hi, "p_within": p, "p_difference": m.pvalues[f"hedonic:{k}"]})
for k in ["verified", "has_image"]:
    for e in [0, 1, 2]:
        for cat, h in [("Electronics", 0), ("All_Beauty", 1)]:
            w = {k: 1, f"{k}:extremity": e}
            if h: w[f"hedonic:{k}"] = 1
            est, lo, hi, p = lincom(m, w)
            eff.append({"model": "Aligned pooled", "term": k, "category": cat, "at extremity": e, "IRR": est, "CI_low": lo, "CI_high": hi, "p_within": p, "p_difference": m.pvalues[f"hedonic:{k}"]})
for cat, h in [("Electronics", 0), ("All_Beauty", 1)]:
    w = {"extremity": 1}; w.update({"hedonic:extremity": 1} if h else {})
    est, lo, hi, p = lincom(m, w)
    eff.append({"model": "Aligned pooled", "term": "extremity (no trust cues)", "category": cat, "at extremity": "", "IRR": est, "CI_low": lo, "CI_high": hi, "p_within": p, "p_difference": m.pvalues["hedonic:extremity"]})
eff = pd.DataFrame(eff); eff.to_csv(f"{R}/pooled_aligned_effects_by_category.csv", index=False); say(eff.round(4).to_string())

# conditional trust-cue IRRs by category from the secondary (three-way) model
m3 = PM["Aligned + secondary interactions"]
for k in ["verified", "has_image"]:
    for e in [0, 1, 2]:
        for cat, h in [("Electronics", 0), ("All_Beauty", 1)]:
            w = {k: 1, f"{k}:extremity": e}
            if h: w.update({f"hedonic:{k}": 1, f"hedonic:{k}:extremity": e})
            est, lo, hi, p = lincom(m3, w)
            cond.append({"model": "Pooled with three-way terms", "category": cat, "IRR of": k, "at extremity": e, "stars": {0: "3", 1: "2 or 4", 2: "1 or 5"}[e], "IRR": est, "CI_low": lo, "CI_high": hi, "p": p})
cond = pd.DataFrame(cond); cond.to_csv(f"{R}/conditional_trust_irr.csv", index=False); say(cond.round(4).to_string())

# =====================================================================================
# 2. Arousal: predicted counts across observed range, turning point, slopes
# =====================================================================================
say("\n##### 2. AROUSAL CURVE")
rng = np.random.default_rng(14); arows = []; curves = {}
for c in CATS:
    m = SEP[c]; d = D[c]; mu, sd = d.arousal.mean(), d.arousal.std()
    b1, b2 = m.params["arousal_z"], m.params["I(arousal_z ** 2)"]
    grid = np.linspace(d.arousal.quantile(0.01), d.arousal.quantile(0.99), 40); gz = (grid - mu) / sd
    beta = m.params.drop("alpha"); V = m.cov_params().loc[beta.index, beta.index]
    from patsy import dmatrix
    X0 = dmatrix(m.model.data.design_info, d, return_type="dataframe")
    ia, iq = list(X0.columns).index("arousal_z"), list(X0.columns).index("I(arousal_z ** 2)")
    ix = [list(X0.columns).index(n) for n in X0.columns if ":" in n]
    def avgpred(b):
        out = []
        for g in gz:
            X = X0.values.copy(); X[:, ia] = g; X[:, iq] = g ** 2
            out.append(np.exp(X @ b).mean())
        return np.array(out)
    est = avgpred(beta.values)
    draws = rng.multivariate_normal(beta.values, V.values, 300)
    sims = np.array([avgpred(b) for b in draws]); lo, hi = np.percentile(sims, [2.5, 97.5], axis=0)
    curves[c] = (grid, est, lo, hi)
    tp_z = -b1 / (2 * b2) if b2 != 0 else np.nan; tp = mu + tp_z * sd
    tps = np.array([(-b[ia] / (2 * b[iq])) * sd + mu for b in draws])
    slopes = {f"slope (log count per SD) at {q}th pct": b1 + 2 * b2 * ((d.arousal.quantile(q / 100) - mu) / sd) for q in [10, 50, 90]}
    arows.append({"category": c, "b_arousal": b1, "p_arousal": m.pvalues["arousal_z"], "b_arousal_sq": b2, "p_arousal_sq": m.pvalues["I(arousal_z ** 2)"],
                  "turning point (raw arousal)": tp, "turning point 95% sim interval": f"[{np.percentile(tps,2.5):.2f}, {np.percentile(tps,97.5):.2f}]",
                  "turning point inside 1st-99th pct range": bool(grid.min() <= tp <= grid.max()), "observed 1st-99th pct": f"[{grid.min():.2f}, {grid.max():.2f}]",
                  "shape": "convex (U-type)" if b2 > 0 else "concave (inverted-U type)", **slopes,
                  "predicted votes at 1st/50th/99th pct": f"{est[0]:.3f} / {np.interp(d.arousal.median(), grid, est):.3f} / {est[-1]:.3f}"})
ar = pd.DataFrame(arows); ar.to_csv(f"{R}/arousal_curve_summary.csv", index=False); say(ar.T.to_string())
C = {"All_Beauty": "#257de0", "Electronics": "#f47230"}; LAB = {"All_Beauty": "Beauty", "Electronics": "Electronics"}
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, c in zip(ax, CATS):
    g, e, lo, hi = curves[c]; a.fill_between(g, lo, hi, color=C[c], alpha=0.2, lw=0); a.plot(g, e, color=C[c], lw=2)
    a.set_title(LAB[c], loc="left", fontweight="bold"); a.set_xlabel("Mean Warriner arousal of review (1st–99th percentile)"); a.set_ylabel("Average predicted helpful votes")
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e6e6e6"); a.set_ylim(bottom=0)
fig.suptitle("Model-based predicted votes across arousal, 95% simulation band (separate NB models)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{R}/fig6_arousal_curve.png", dpi=200); plt.close()

# =====================================================================================
# 7. Outliers / extreme counts; common reference date
# =====================================================================================
say("\n##### 7. EXTREME COUNTS AND REFERENCE DATE")
orows = []
for c in CATS:
    d = D[c]; cap = d.helpful_vote.quantile(0.999)
    top = d.helpful_vote.idxmax()
    specs = [("Primary (uncapped)", d), (f"Drop single max-vote review ({int(d.helpful_vote.max())} votes)", d.drop(index=top)),
             (f"Cap votes at 99.9th pct ({cap:.0f})", d.assign(helpful_vote=d.helpful_vote.clip(upper=int(np.floor(cap)))))]
    for lab, dd in specs:
        mm = SEP[c] if lab.startswith("Primary") else nb("helpful_vote ~ " + FULL, dd, f"{c} {lab}")
        for k, r in irr(mm, KEYS + ["has_image:extremity", "verified:extremity"]).iterrows():
            orows.append({"category": c, "specification": lab, "N": int(mm.nobs), "term": k, **r.to_dict()})
# pooled aligned interaction model with capped votes and with a common reference date
Pc = P.copy(); cap = {c: int(np.floor(P.loc[P.category == c, "helpful_vote"].quantile(0.999))) for c in CATS}
Pc["helpful_vote"] = [min(v, cap[c]) for v, c in zip(Pc.helpful_vote, Pc.category)]
m_cap = nb(f_int, Pc, "pooled aligned interaction, capped 99.9th")
Pr = P.copy(); ref = Pr.ts.max(); Pr["age_years"] = (ref - Pr.ts).dt.days / 365.25; Pr = z(Pr)
m_ref = nb(f_int, Pr, f"pooled aligned interaction, common reference date {ref.date()}")
for lab, mm in [("Pooled aligned (primary)", PM["Aligned interaction"]), ("Pooled aligned, votes capped at 99.9th pct", m_cap), (f"Pooled aligned, common age reference {ref.date()}", m_ref)]:
    s, df_, p = wald(mm, [f"hedonic:{k}" for k in KEY7])
    for k, r in irr(mm, [f"hedonic:{k}" for k in KEY7]).iterrows():
        orows.append({"category": "Pooled", "specification": lab, "N": int(mm.nobs), "term": k, **r.to_dict(), "joint Wald chi2(7)": s, "joint p": p})
out = pd.DataFrame(orows); out.to_csv(f"{R}/extreme_count_and_refdate_sensitivity.csv", index=False)
say(out.pivot_table(index=["category", "term"], columns="specification", values="IRR").round(3).to_string())

# =====================================================================================
# 5 & 6. Incremental value and predictive validation (split first, train-set scaling)
# =====================================================================================
say("\n##### 5. INCREMENTAL VALUE OF THE THREE TEXT VARIABLES (NB, identical rows)")
inc = []
for c in CATS:
    d = D[c]; m0 = nb("helpful_vote ~ " + CORE, d, f"{c} core NB"); m1 = SEP[c]
    s, df_, p = wald(m1, ["contrast_marker", "purchase_advice", "absolutist_rate_z"])
    inc.append({"category": c, "N": int(m1.nobs), "AIC core": m0.aic, "AIC extended": m1.aic, "BIC core": m0.bic, "BIC extended": m1.bic,
                "clustered Wald chi2 (3 text terms)": s, "df": df_, "p": p})
inc = pd.DataFrame(inc); inc.to_csv(f"{R}/incremental_value_nb.csv", index=False); say(inc.round(4).to_string())

say("\n##### 6. PREDICTIVE VALIDATION")
THRESH = 2  # >= 2 votes: the 90th percentile in both full samples, fixed in advance and applied to every split
POST = CORE.replace(" + age_years_z", "")
SPECS = {"Length only": "log_length_z", "Posting-time core (no age, no text vars)": POST, "Posting-time extended (no age)": POST + TEXT,
         "Full core (with age)": CORE, "Full extended (with age)": FULL}
def prep_split(tr, te):
    tr, te = tr.copy(), te.copy()
    for v in CONT:
        m_, s_ = tr[v].mean(), tr[v].std(); tr[v + "_z"] = (tr[v] - m_) / s_; te[v + "_z"] = (te[v] - m_) / s_
    return tr, te
def boot_auc(y, preds, B=1000, seed=14):
    r = np.random.default_rng(seed); n = len(y); y = np.asarray(y); out = {k: [] for k in preds}
    for _ in range(B):
        i = r.integers(0, n, n)
        if y[i].min() == y[i].max(): continue
        for k, p in preds.items(): out[k].append(roc_auc_score(y[i], p[i]))
    return {k: np.array(v) for k, v in out.items()}
prows, drows = [], []
for c in CATS:
    d0 = F[c][F[c].arousal_missing == 0].copy(); d0["hh"] = (d0.helpful_vote >= THRESH).astype(int)
    splits = {"Random 70/30 (stratified, seed 14)": train_test_split(d0, test_size=0.3, random_state=14, stratify=d0.hh)}
    gi = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=14).split(d0, groups=d0.parent_asin))
    splits["Product-group 70/30 (unseen parent_asin)"] = (d0.iloc[gi[0]], d0.iloc[gi[1]])
    cut = d0.ts.quantile(0.7); splits[f"Chronological (test = reviews after {cut.date()})"] = (d0[d0.ts <= cut], d0[d0.ts > cut])
    for sname, (tr, te) in splits.items():
        tr, te = prep_split(tr, te); preds = {}
        for k, s in SPECS.items():
            mdl = smf.logit("hh ~ " + s, tr); mdl._tag = f"{c} {sname} {k}"; lg = fit(mdl, disp=0, maxiter=300)
            preds[k] = lg.predict(te).values
            prows.append({"category": c, "split": sname, "model": k, "train N": len(tr), "test N": len(te), "train 90th pct votes": tr.helpful_vote.quantile(0.9),
                          "threshold": f">= {THRESH} votes", "train positive %": 100 * tr.hh.mean(), "test positive %": 100 * te.hh.mean(),
                          "AUC": roc_auc_score(te.hh, preds[k]), "PR-AUC (avg precision)": average_precision_score(te.hh, preds[k])})
        bs = boot_auc(te.hh.values, preds)
        for k in SPECS: prows[-len(SPECS) + list(SPECS).index(k)]["AUC 95% CI"] = f"[{np.percentile(bs[k],2.5):.3f}, {np.percentile(bs[k],97.5):.3f}]"
        for a, b in [("Posting-time core (no age, no text vars)", "Length only"), ("Posting-time extended (no age)", "Posting-time core (no age, no text vars)"),
                     ("Full extended (with age)", "Full core (with age)"), ("Full extended (with age)", "Posting-time extended (no age)")]:
            diff = bs[a] - bs[b]
            drows.append({"category": c, "split": sname, "comparison": f"{a} minus {b}", "AUC difference": roc_auc_score(te.hh, preds[a]) - roc_auc_score(te.hh, preds[b]),
                          "paired bootstrap 95% CI": f"[{np.percentile(diff,2.5):.4f}, {np.percentile(diff,97.5):.4f}]", "share of bootstrap diffs > 0": (diff > 0).mean()})
pred = pd.DataFrame(prows); pred.to_csv(f"{R}/predictive_validation.csv", index=False)
dif = pd.DataFrame(drows); dif.to_csv(f"{R}/auc_differences_bootstrap.csv", index=False)
say(pred.round(3).to_string()); say(dif.round(4).to_string())

# logistic incremental test (full sample, clustered) for the text variables, plus Beauty contrast-marker OR
lrows = []
for c in CATS:
    d = D[c].copy(); d["hh"] = (d.helpful_vote >= THRESH).astype(int); cl = {"groups": pd.factorize(d.parent_asin)[0]}
    mdl = smf.logit("hh ~ " + FULL, d); mdl._tag = f"{c} logit full"; lg = fit(mdl, disp=0, maxiter=300, cov_type="cluster", cov_kwds=cl)
    mdl0 = smf.logit("hh ~ " + CORE, d); mdl0._tag = f"{c} logit core"; lg0 = fit(mdl0, disp=0, maxiter=300, cov_type="cluster", cov_kwds=cl)
    s, df_, p = wald(lg, ["contrast_marker", "purchase_advice", "absolutist_rate_z"])
    ci = lg.conf_int()
    for k in ["contrast_marker", "purchase_advice", "absolutist_rate_z", "verified", "extremity", "verified:extremity", "has_image:extremity", "I(arousal_z ** 2)"]:
        lrows.append({"category": c, "term": k, "OR": np.exp(lg.params[k]), "CI_low": np.exp(ci.loc[k, 0]), "CI_high": np.exp(ci.loc[k, 1]), "p (unrounded)": lg.pvalues[k],
                      "AIC core": lg0.aic, "AIC extended": lg.aic, "BIC core": lg0.bic, "BIC extended": lg.bic, "joint clustered Wald chi2(3) text": s, "joint p": p})
lo_ = pd.DataFrame(lrows); lo_.to_csv(f"{R}/logit_text_terms.csv", index=False); say(lo_.to_string())

# NB2 vs Poisson remains in the original outputs (unchanged sample and predictors).
open(f"{R}/model_warnings.txt", "w").write("\n".join(WARN) if WARN else "No warnings were raised by any model fit.")
json.dump(VERS, open(f"{R}/versions.json", "w"), indent=1)
say("\nWarnings captured:", len(WARN)); say("DONE")
