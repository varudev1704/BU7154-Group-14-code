# Writes markdown tables for the revised report appendices straight from outputs/revision (no hand-copied numbers).
import pandas as pd, numpy as np
R="outputs/revision"
def f(x,d=2): return f"{x:.{d}f}"
def pv(p): return "<0.001" if p<0.001 else f"{p:.3f}"
L={"Intercept":"Intercept","log_length_z":"Length (log, +1 SD)","extremity":"Extremity (+1 step)","negative":"Negative (1–2★)","verified":"Verified","has_image":"Has image",
 "age_years_z":"Review age (+1 SD)","sentiment_z":"Sentiment (+1 SD)","arousal_z":"Arousal (+1 SD)","I(arousal_z ** 2)":"Arousal²","contrast_marker":"Contrast marker",
 "purchase_advice":"Purchase advice","absolutist_rate_z":"Absolutist rate (+1 SD)","verified:extremity":"Verified × extremity","has_image:extremity":"Image × extremity"}
nb={c:pd.read_csv(f"{R}/{c}_primary_nb_irr.csv",index_col=0) for c in ["All_Beauty","Electronics"]}
lg={c:pd.read_csv(f"outputs/{c}_logit_or.csv",index_col=0) for c in ["All_Beauty","Electronics"]}
lg={c:t.rename(index={"two_sided":"contrast_marker","recommend":"purchase_advice"}) for c,t in lg.items()}
out=["| Term | Beauty NB IRR [95% CI], p | Electronics NB IRR [95% CI], p | Beauty logit OR [95% CI], p | Electronics logit OR [95% CI], p |","|---|---|---|---|---|"]
for k,lab in L.items():
    cells=[]
    for t in [nb["All_Beauty"],nb["Electronics"]]: r=t.loc[k]; cells.append(f"{f(r.IRR)} [{f(r.CI_low)}, {f(r.CI_high)}], {pv(r.p)}")
    for t in [lg["All_Beauty"],lg["Electronics"]]: r=t.loc[k]; cells.append(f"{f(r.OR)} [{f(r.CI_low)}, {f(r.CI_high)}], {pv(r.p)}")
    out.append(f"| {lab} | "+" | ".join(cells)+" |")
pi=pd.read_csv(f"{R}/pooled_aligned_interaction_irr.csv",index_col=0)
out2=["| Term | IRR [95% CI] | p |","|---|---|---|"]
for k,r in pi.iterrows():
    lab=k.replace("hedonic:","Beauty × ").replace("hedonic","Beauty (category dummy)")
    for a,b in L.items(): lab=lab.replace(a,b) if a!="Intercept" else lab
    out2.append(f"| {lab} | {f(r.IRR)} [{f(r.CI_low)}, {f(r.CI_high)}] | {pv(r.p)} |")
open(f"{R}/report_appendix_tables.md","w").write("\n".join(out)+"\n\nPOOLED\n\n"+"\n".join(out2)+"\n")
print("\n".join(out)); print(); print("\n".join(out2))
