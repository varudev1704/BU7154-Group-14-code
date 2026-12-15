# Builds "BU7154 Group 14 code (Colab) REVISED.ipynb" from the existing Colab notebook without changing the original.
import re, nbformat as nbf
SRC = "BU7154 Group 14 code (Colab).ipynb"; DST = "BU7154 Group 14 code (Colab) REVISED.ipynb"
nb = nbf.read(SRC, as_version=4); old = nb.cells
md = lambda s: nbf.v4.new_markdown_cell(s); code = lambda s: nbf.v4.new_code_cell(s)
def find(prefix): return next(i for i, c in enumerate(old) if c.source.lstrip().startswith(prefix))
def agg(s): return s.replace('matplotlib.use("Agg")', 'pass')

# ---- edits to existing cells ----
old[0].source = old[0].source.replace("# BU7154 Group 14: What makes an Amazon review helpful? Beauty vs Electronics",
    "# BU7154 Group 14: Same Cue, Different Payoff — Amazon review helpfulness in Beauty and Electronics (REVISED)") + """

**Revision (10 Dec 2026).** This is a separate, revised copy; the original notebook is unchanged. Parts A–E are the original analysis, kept as the baseline. **Part F** adds the revision checks: data integrity, missing-arousal sensitivity, aligned pooled models, conditional IRRs, the arousal curve, incremental value of the text variables, predictive validation with uncertainty, and extreme-count sensitivity. **Part G** holds the human-validation steps, which are **not done yet** and must be completed by group members. `RESAMPLE` now defaults to `False`, so the saved samples are reused and never overwritten."""
i = find("# Settings"); old[i].source = old[i].source.replace("RESAMPLE = True", "RESAMPLE = False   # default in the revised notebook: reuse the preserved samples")

i = find("# Cell 4"); old[i].source = '''# Cell 4: check reproducibility against any saved sample, then save the sample and pilot file to Drive
# Revised: compares full rows (not just three ID columns) and prints a content hash; never overwrites a saved sample that differs.
import os, random, hashlib
KEY = ["user_id", "parent_asin", "timestamp"]
def content_hash(df):
    return hashlib.sha256(df.astype(str).to_csv(index=False).encode("utf-8")).hexdigest()
for cat, sample in samples.items():
    path = f"{OUT}/{cat}_sample_{SAMPLE_SIZE}.csv"
    if RESAMPLE and os.path.exists(path):
        old = pd.read_csv(path, keep_default_na=False, dtype=str)
        new = sample.astype(str)[old.columns] if set(old.columns) <= set(sample.columns) else sample.astype(str)
        same_keys = old[KEY].reset_index(drop=True).equals(new[KEY].reset_index(drop=True))
        same_rows = old.reset_index(drop=True).equals(new.reset_index(drop=True))
        print(f"{cat}: same IDs in same order? {same_keys} | identical full rows? {same_rows}")
        if not same_rows:
            print(f"  {cat}: draw differs from the preserved sample, so the saved file is NOT overwritten")
            continue
    if RESAMPLE and not os.path.exists(path):
        sample.to_csv(path, index=False, encoding="utf-8-sig")
        pilot_rows = random.Random(SEED).sample(range(len(sample)), 200)
        sample.iloc[sorted(pilot_rows)].to_csv(f"{OUT}/{cat}_pilot_200.csv", index=False, encoding="utf-8-sig")
    saved = pd.read_csv(path, keep_default_na=False, dtype=str)
    print(f"{cat}: SHA-256 of saved sample content = {content_hash(saved)}")
print("Files in project folder:", sorted(os.listdir(OUT)))
print("Reference hashes of the group's original samples (computed 10 Dec 2026):")
print("  All_Beauty  1707249670cfeb53a91217e2053568f301b56cd8bf0b5004048a9a3cc272d672")
print("  Electronics 1379e209ba30394d77b9c74ca35e62c29635ca04e4267299b2b9ed5818a8e53c")'''

i = find("**Data log**"); old[i].source = old[i].source.replace(
    "| Rows used in the models (Step 5) |", "| Exact duplicate records in sample | 11 pairs (source file repeats lines; kept, sensitivity in Part F) | 0 |\n| Reproducibility | Fresh re-draw on 9 Dec 2026 matched the saved sample on user_id, parent_asin and timestamp, in order; full-row check: run Cell 4 with `RESAMPLE = True` | same |\n| Rows used in the models (Step 5) |")
for c in old:
    if c.cell_type == "code":
        c.source = c.source.replace('warnings.filterwarnings("ignore")', 'warnings.simplefilter("once")   # revised: warnings are shown, not hidden')
i = find("---\n## Step 4b"); old[i].source = """---
## Step 4b: Text-mining variables (revised wording; code unchanged)
The column names in the feature files stay `two_sided` and `recommend` so the original cells still run. Part F renames them to what they actually measure.
- **`two_sided` → `contrast_marker` [noisy proxy]**: the text contains a contrast word (*but, however, downside…*). This does **not** guarantee both pros and cons: “can't help but love it” is flagged, “Great colour. Poor quality.” is missed. Schlosser (2011) motivates it; it is not a direct measure of her construct.
- **`recommend` → `purchase_advice`**: explicit advice to buy **or** not to buy (*I recommend, don't buy, save your money…*). It mixes endorsements and warnings, and “buy one” can flag promotional text. Packard & Berger (2017) motivates it but does not predict the combined effect.
- **`absolutist_rate` [E, lexical proxy]**: dictionary words per 100 words (Al-Mosaiwi & Johnstone, 2018). Ordinary phrases such as “all day” count, so it is not a measure of psychological absolutism. A rate is used (not a 0/1 flag) because the handout asks for rates per 100 words; no review has zero words.
- **`arousal²`** is added in the models to check for a non-linear arousal pattern (Yin, Bond & Zhang, 2017).

The file `outputs/textvar_flag_checks.txt` (300-character excerpts, two variables only) is superseded by the full-text validation files in Part G."""

# restored course Cell 8 after Step 4 questions
i4 = find("**Questions**\n- **Mean and variance")
cell8 = [md("""---
## Course Cell 8 (restored): one variable at a time
The original Cell 8 panels (length, trust cue, **sentiment**, review age) for both categories, on the full 20,000-review samples. Bins include their upper edge, so a sentiment of exactly 0 falls in the “−0.5 to 0” bin."""),
    code(agg(open("analysis/s11_validation_sheets.py").read().split("# ---------- restored course Cell 8")[1].split("\n", 1)[1].replace(
        'import os, re, random', '') ).replace("C = {", 'import os, numpy as np, pandas as pd, matplotlib.pyplot as plt\nR = "outputs/revision"; os.makedirs(R, exist_ok=True); CATS = ["All_Beauty", "Electronics"]\nC = {', 1)
        .replace("print(pd.DataFrame(summary).to_string()); ", "") + '\nfrom IPython.display import Image, display; display(Image(f"{R}/fig2_cell8_first_look.png", width=850))'),
    md("""**Questions (draft answers from the outputs above; the group must check and own them)**
- *Which feature shows the strongest pattern?* Length. The share of reviews with at least one vote rises from 14.8% (1–10 words) to 56.7% (101+ words) in Beauty and from 7.7% to 60.2% in Electronics. Images are next: 46.1% vs 24.7% (Beauty) and 42.7% vs 20.6% (Electronics).
- *Which patterns might be explained by another variable? How could you check?* The sentiment pattern is U-shaped (very negative reviews are voted on most often), but very negative reviews are also longer and have low star ratings. Unverified Electronics reviews are voted on more often than verified ones (31.5% vs 20.8%), which may reflect review age or length. A model that includes length, rating and age at the same time (Step 6) is the check.
- *Why is one variable at a time not enough?* Each bar mixes the variable with everything correlated with it, shows no uncertainty, and ignores how long a review has been visible. These charts raise questions for the models; they do not answer them.""")]
old[i4 + 1:i4 + 1] = cell8

for c in old:
    if c.cell_type == "markdown" and c.source.startswith("---\n## Extension: Comparing product types"):
        c.source += "\n\n**Revision note:** this is the *original baseline* pooled specification. It omits the two trust-cue × extremity terms and uses the linear arousal interaction only. Part F fits the aligned version, which is the one the revised report uses."
    if c.cell_type == "markdown" and c.source.startswith("---\n# Part E"):
        c.source = "---\n# Part E: Original report figures (superseded by Part F figures; kept for comparison)"
    if c.cell_type == "code" and c.source.startswith("from IPython.display import Image, display\nfor f in [\"fig1"):
        c.source = c.source  # original display kept

# ---- Part F: revision analyses ----
F = [md("""---
# Part F: Revision analyses
All results are written to `outputs/revision/`. Model warnings are captured and saved to `model_warnings.txt` rather than suppressed. Every model reports its N, convergence and whether all standard errors are finite.

**Specifications used below**
- **Core:** `log_length_z + extremity + negative + verified + has_image + age_years_z + sentiment_z + arousal_z + arousal_z² + verified:extremity + has_image:extremity`
- **Extended (primary):** core + `contrast_marker + purchase_advice + absolutist_rate_z`. Identical to the original Step 6 model; only the names change.
- **Aligned pooled:** `hedonic` + extended, with common pooled z-scaling. The main moderation test adds `hedonic ×` {length, extremity, negative, verified, image, sentiment, arousal}: 7 df.
- **Secondary (exploratory):** adds `hedonic × verified × extremity`, `hedonic × image × extremity` (all lower-order terms already present) and `hedonic × arousal²`: 3 df.

`hedonic` = 1 for every All_Beauty review. It identifies the **category**, not a measured product characteristic.""")]
src = agg(open("analysis/s10_revision.py").read())
parts = re.split(r"\n(?=# =+\n# )", src)
for p in parts:
    F.append(code(p.strip()))
F.append(md("**Duplicate records.** The Beauty sample contains 11 exact duplicate pairs because the source file repeats some lines. The next cell refits the Beauty model without them."))
F.append(code(agg(open("analysis/s12_duplicates.py").read())))
F.append(md("**Revised figures** (numbered as in the revised report)."))
F.append(code(agg(open("analysis/s13_figures_revised.py").read()) + '''
from IPython.display import Image, display
for f in ["fig1_vote_distribution", "fig2_cell8_first_look", "fig3_irr_forest", "fig4_roc", "fig5_pooled_by_category", "fig6_arousal_curve"]:
    display(Image(f"outputs/revision/{f}.png", width=850))'''))
F.append(md("""**How to read Part F**
- *Category moderation:* use the clustered Wald test in `pooled_wald_tests.csv`. The likelihood-ratio line is descriptive only, because it ignores clustering.
- *Trust cues:* with the extremity interactions in the model, `verified` and `has_image` on their own refer to **3-star** reviews. `conditional_trust_irr.csv` gives the IRR at extremity 0, 1 and 2, each with its own CI.
- *Arousal:* look at `fig6_arousal_curve.png` and `arousal_curve_summary.csv`, not the linear IRR alone.
- *Predictive value:* AUC differences come with paired bootstrap CIs. Random, product-group and chronological splits are all retrospective: they rank reviews by votes already accumulated, not by votes in a fixed future window."""))

# ---- Part G: human validation ----
G = [md("""---
# Part G: Human validation — NOT YET DONE (group task)
Part F's `s11` step writes the files below to `outputs/revision/human_validation/`. Nothing in them is coded by the computer.
1. **Product type:** `<category>_product_type_coding_coder_A.csv` and `_coder_B.csv`. These are 30 reviews per category taken from the 200-review pilot set, with ratings and votes hidden. Two members code each one independently as H / U / MIXED / UNCLEAR, following `CODING_RULES.txt`.
2. **Text variables:** for each category and variable, 25 flagged and 25 unflagged reviews with full text and the matched words. Answer the question in each row.
3. Then run the two cells below. They report agreement **before** any reconciliation."""),
     code(agg(open("analysis/s11_validation_sheets.py").read().split("# ---------- restored course Cell 8")[0])),
     code('''# Product-type agreement (runs only once both coders have filled their files)
import pandas as pd, os
from sklearn.metrics import cohen_kappa_score
V = "outputs/revision/human_validation"; col = "product_type (H / U / MIXED / UNCLEAR)"
for c in ["All_Beauty", "Electronics"]:
    a = pd.read_csv(f"{V}/{c}_product_type_coding_coder_A.csv", keep_default_na=False)
    b = pd.read_csv(f"{V}/{c}_product_type_coding_coder_B.csv", keep_default_na=False)
    if (a[col].str.strip() == "").any() or (b[col].str.strip() == "").any():
        print(f"{c}: PENDING — coding not complete"); continue
    x, y = a[col].str.upper().str.strip(), b[col].str.upper().str.strip()
    print(f"{c}: agreement {100*(x==y).mean():.1f}% | Cohen's kappa {cohen_kappa_score(x, y):.2f}")
    print("  coder A counts:", x.value_counts().to_dict(), "| coder B counts:", y.value_counts().to_dict())'''),
     code('''# Text-variable precision among FLAGGED reviews (recall cannot be estimated from these files)
import glob
for f in sorted(glob.glob(f"{V}/*_flagged_25.csv")):
    d = pd.read_csv(f, keep_default_na=False); name = os.path.basename(f)
    if (d.coder_A_judgement.str.strip() == "").any():
        print(name, "PENDING"); continue
    ok = d.coder_A_judgement.str.upper().str.strip().isin(["Y", "ENDORSE", "WARN"])
    msg = f"{name}: coder A precision {100*ok.mean():.0f}% (n={len(d)})"
    if (d.coder_B_judgement.str.strip() != "").all():
        okb = d.coder_B_judgement.str.upper().str.strip().isin(["Y", "ENDORSE", "WARN"])
        msg += f" | coder B {100*okb.mean():.0f}% | A-B agreement {100*(ok==okb).mean():.0f}%"
    print(msg)''')]

ref_i = next(i for i, c in enumerate(old) if c.source.startswith("---\n### References"))
cells = old[:ref_i] + F + G + old[ref_i:]
nb.cells = cells
nbf.write(nb, DST); print(len(cells), "cells ->", DST)
