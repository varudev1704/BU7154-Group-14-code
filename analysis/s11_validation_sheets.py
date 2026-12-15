# Human-validation files (P1 items 1 and 4) and the restored course Cell 8 figure (P1 item 7).
# Nothing here is coded by the computer: every judgement column is left blank for group members.
import os, re, random, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "outputs/revision"; V = f"{R}/human_validation"; os.makedirs(V, exist_ok=True)
CATS = ["All_Beauty", "Electronics"]; SEED = "BU7154G14"
TWO = r"\b(?:but|however|although|though|except|downside|downsides|drawback|drawbacks|cons|on the other hand|only complaint|only issue|only problem|only negative)\b"
REC = (r"\b(?:i (?:would |'d |highly |definitely |totally |strongly )?recommend|(?:highly|definitely|would|totally|strongly) recommend|"
       r"recommend (?:it|this|them|these)|(?:would not|wouldn't|do not|don't|cannot|can't|never) recommend|not recommend|"
       r"(?:do not|don't) (?:buy|waste|bother)|save your money|stay away|avoid (?:it|this)|must have|must buy|buy (?:it|this|one)|go for it)\b")
ABS = r"\b(?:always|never|completely|totally|entirely|absolutely|nothing|everything|every|all|constantly|definitely|whole|ever|everyone|everybody)\b"
VARS = {"contrast_marker": TWO, "purchase_advice": REC, "absolutist_rate": ABS}
QUESTION = {"contrast_marker": "Does the review actually present BOTH a positive and a negative point about the product? (Y/N)",
            "purchase_advice": "Does the review give explicit advice to buy or not to buy? Write ENDORSE, WARN or NO",
            "absolutist_rate": "Is at least one matched word used in an absolute, all-or-nothing sense (not e.g. 'all day', 'every day')? (Y/N)"}
summary = []
for c in CATS:
    d = pd.read_csv(f"outputs/{c}_features.csv", keep_default_na=False)
    d["review_id"] = [f"{c[:2].upper()}-{i:05d}" for i in range(len(d))]   # row position in the 20,000-review sample file
    body = d["text"].str.lower()
    for v, pat in VARS.items():
        flag = body.str.contains(pat) if v != "absolutist_rate" else body.str.count(pat) > 0
        for kind, pool in [("flagged", d[flag]), ("unflagged", d[~flag])]:
            s = pool.sample(25, random_state=14)
            out = pd.DataFrame({"review_id": s.review_id, "parent_asin": s.parent_asin, "user_id": s.user_id, "timestamp": s.timestamp,
                                "matched_terms": [", ".join(sorted(set(m.group(0) for m in re.finditer(pat, t)))) for t in body[s.index]],
                                "title": s.title, "full_text": s.text,
                                "question": QUESTION[v], "coder_A_judgement": "", "coder_A_reason": "", "coder_B_judgement": "", "coder_B_reason": ""})
            out.to_csv(f"{V}/{c}_{v}_{kind}_25.csv", index=False, encoding="utf-8-sig")
        summary.append({"category": c, "variable": v, "flagged %": round(100 * flag.mean(), 1), "files": f"{c}_{v}_flagged_25.csv / _unflagged_25.csv"})
    # Blinded product-type coding sheet: 30 reviews drawn from the 200-review pilot set, no votes or ratings shown
    raw = pd.read_csv(f"data/{c}_sample_20000.csv", keep_default_na=False)
    pilot_rows = sorted(random.Random(SEED).sample(range(len(raw)), 200))       # identical to Cell 4's pilot file
    pick = sorted(random.Random(SEED + "-coding").sample(pilot_rows, 30))
    p = raw.iloc[pick]
    sheet = pd.DataFrame({"coding_id": [f"{c[:2].upper()}-P{i+1:02d}" for i in range(30)], "review_id": [f"{c[:2].upper()}-{i:05d}" for i in pick],
                          "parent_asin": p.parent_asin.values, "title": p.title.values,
                          "full_text": p.text.str.replace(r"<br\s*/?>", " ", regex=True).values,
                          "product_type (H / U / MIXED / UNCLEAR)": "", "reason (what the PRODUCT is bought for, not the reviewer's mood)": "", "used product metadata? (Y/N)": ""})
    for coder in ["coder_A", "coder_B"]:
        sheet.to_csv(f"{V}/{c}_product_type_coding_{coder}.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(summary).to_csv(f"{V}/README_validation_files.csv", index=False)
open(f"{V}/CODING_RULES.txt", "w").write("""PRODUCT-TYPE CODING RULES (two coders, independently, before discussing)
H = the product is bought mainly for pleasure, sensory experience, appearance or self-expression.
U = the product is bought mainly to perform a function or solve a practical problem.
MIXED = clearly both. UNCLEAR = the text does not tell you what the product is.
Code the PRODUCT, not the reviewer's emotion: "I love it!" about a phone charger is still U.
If the product is ambiguous, you may look up the parent_asin on Amazon or in the product metadata; record Y in the metadata column.
Ratings and helpful votes are deliberately hidden. Do not look them up.
After both coders finish, run the agreement cell in the notebook (percentage agreement and Cohen's kappa) BEFORE reconciling.
Even perfect agreement shows only that the category label is reasonable; it cannot separate product-type effects from other category differences.

TEXT-VARIABLE VALIDATION
Each *_flagged_25.csv holds 25 reviews the dictionary flagged; *_unflagged_25.csv holds 25 it did not.
Answer the question in each row. Precision = share of flagged reviews judged correct.
The unflagged files show examples of missed cases; 25 rows are too few to estimate recall reliably.
""")

# ---------- restored course Cell 8 (four original panels, both categories, exact bin labels) ----------
C = {"All_Beauty": "#257de0", "Electronics": "#f47230"}; LAB = {"All_Beauty": "Beauty", "Electronics": "Electronics"}
F = {c: pd.read_csv(f"outputs/{c}_features.csv", keep_default_na=False) for c in CATS}
def share(f, by): return f.assign(any=100 * (f.helpful_vote > 0)).groupby(by, observed=True)["any"].mean()
panels = [("1. By review length (words)", lambda f: share(f, pd.cut(f.word_count, [0, 10, 25, 50, 100, np.inf], labels=["1–10", "11–25", "26–50", "51–100", "101+"]))),
          ("2. By trust cue", lambda f: pd.Series({"Not verified": share(f, "verified")[0], "Verified": share(f, "verified")[1], "No image": share(f, "has_image")[0], "Has image": share(f, "has_image")[1]})),
          ("3. By sentiment (VADER compound)", lambda f: share(f, pd.cut(f.sentiment, [-1.01, -0.5, 0, 0.5, 1.01], labels=["−1 to −0.5", "−0.5 to 0\n(incl. 0)", "0 to 0.5", "0.5 to 1"]))),
          ("4. By review age (years)", lambda f: share(f, pd.cut(f.age_years, [-0.01, 1, 2, 4, 8, np.inf], labels=["0–1", "1–2", "2–4", "4–8", "8+"])))]
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5)); W = 0.38; rows = []
for a, (t, fn) in zip(ax.flat, panels):
    for i, c in enumerate(CATS):
        s = fn(F[c]); x = np.arange(len(s)); a.bar(x + (i - 0.5) * W, s.values, W - 0.04, color=C[c], label=LAB[c])
        rows += [{"panel": t, "category": c, "group": str(k).replace("\n", " "), "% with >=1 vote": round(v, 1)} for k, v in s.items()]
    a.set_xticks(x, [str(k) for k in s.index]); a.set_title(t, loc="left", fontweight="bold"); a.set_ylabel("% with ≥1 helpful vote")
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True)
ax[0, 0].legend(frameon=False); fig.suptitle("Share of reviews with at least one helpful vote (full 20,000-review samples; bins are upper-inclusive)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{R}/fig2_cell8_first_look.png", dpi=200); plt.close()
pd.DataFrame(rows).to_csv(f"{R}/fig2_cell8_values.csv", index=False)
print(pd.DataFrame(summary).to_string()); print(pd.DataFrame(rows).to_string())
