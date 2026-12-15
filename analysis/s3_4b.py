import pandas as pd, numpy as np, re
HED = r"\b(?:fun|exciting|excited|excite|delightful|delight|delighted|thrilling|thrilled|enjoyable|enjoy|enjoyed|enjoys)\b"
UT  = r"\b(?:effective|effectively|functional|function|functions|necessary|practical)\b"
# Step 4b dictionaries
TWO_SIDED = r"\b(?:but|however|although|though|except|downside|downsides|drawback|drawbacks|cons|on the other hand|only complaint|only issue|only problem|only negative)\b"
RECOMMEND = (r"\b(?:i (?:would |'d |highly |definitely |totally |strongly )?recommend|(?:highly|definitely|would|totally|strongly) recommend|"
             r"recommend (?:it|this|them|these)|(?:would not|wouldn't|do not|don't|cannot|can't|never) recommend|not recommend|"
             r"(?:do not|don't) (?:buy|waste|bother)|save your money|stay away|avoid (?:it|this)|must have|must buy|buy (?:it|this|one)|go for it)\b")
ABSOLUT = r"\b(?:always|never|completely|totally|entirely|absolutely|nothing|everything|every|all|constantly|definitely|whole|ever|everyone|everybody)\b"
rows=[]; checks=open("outputs/textvar_flag_checks.txt","w")
for CAT in ["All_Beauty","Electronics"]:
    d = pd.read_csv(f"outputs/{CAT}_features.csv", keep_default_na=False)
    t = (d["title"]+" "+d["text"]).str.lower()
    h, u = t.str.contains(HED), t.str.contains(UT)
    rows.append({"Category":CAT,"% HED":h.mean()*100,"% UT":u.mean()*100,"% both":(h&u).mean()*100,
                 "% any":(h|u).mean()*100,"HED:UT ratio":h.mean()/u.mean()})
    print(f"\n{CAT} top HED words:", t.str.findall(HED).explode().value_counts().head(5).to_dict())
    print(f"{CAT} top UT words:", t.str.findall(UT).explode().value_counts().head(5).to_dict())
    body = d["text"].str.lower()
    d["two_sided"] = body.str.contains(TWO_SIDED).astype(int)
    d["recommend"] = body.str.contains(RECOMMEND).astype(int)
    d["absolutist_rate"] = 100*body.str.count(ABSOLUT)/d["word_count"]
    for v in ["two_sided","recommend"]:
        print(f"{CAT} {v}: {d[v].mean()*100:.1f}% flagged | mean words flagged={d.loc[d[v]==1,'word_count'].mean():.0f} vs not={d.loc[d[v]==0,'word_count'].mean():.0f}")
        checks.write(f"\n\n##### {CAT} — {v}: 20 random flagged reviews\n")
        for i,r in d[d[v]==1].sample(20, random_state=14).iterrows():
            checks.write(f"- [{r.rating:.0f}*] {r.text[:300]}\n")
    print(f"{CAT} absolutist_rate mean={d['absolutist_rate'].mean():.2f}")
    d.to_csv(f"outputs/{CAT}_features.csv", index=False, encoding="utf-8-sig")
print("\nStep 3 Voss check (correct per-category):"); print(pd.DataFrame(rows).round(2).to_string(index=False))
pd.DataFrame(rows).round(2).to_csv("outputs/step3_voss_check.csv", index=False)
