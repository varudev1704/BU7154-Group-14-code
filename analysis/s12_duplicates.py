# Sensitivity: drop exact duplicate records (11 pairs found in the Beauty sample; the source file contains repeated lines).
import pandas as pd, numpy as np, statsmodels.formula.api as smf
R="outputs/revision"; CONT=["log_length","age_years","sentiment","arousal","absolutist_rate"]
FULL="log_length_z + extremity + negative + verified + has_image + age_years_z + sentiment_z + arousal_z + I(arousal_z**2) + verified:extremity + has_image:extremity + contrast_marker + purchase_advice + absolutist_rate_z"
d=pd.read_csv("outputs/All_Beauty_features.csv",keep_default_na=False).rename(columns={"two_sided":"contrast_marker","recommend":"purchase_advice"})
raw=pd.read_csv("data/All_Beauty_sample_20000.csv",keep_default_na=False,dtype=str)
keep=~raw.duplicated(keep="first")
rows=[]
for lab,dd in [("Primary",d),("Exact duplicates removed",d[keep.values])]:
    dd=dd.copy(); dd["arousal"]=pd.to_numeric(dd.arousal,errors="coerce"); dd=dd.dropna(subset=["arousal"])
    for c in CONT: dd[c+"_z"]=(dd[c]-dd[c].mean())/dd[c].std()
    cl={"groups":pd.factorize(dd.parent_asin)[0]}
    po=smf.poisson("helpful_vote ~ "+FULL,dd).fit(disp=0,maxiter=300)
    m=smf.negativebinomial("helpful_vote ~ "+FULL,dd).fit(start_params=np.append(po.params.values,1.0),disp=0,method="newton",maxiter=500,cov_type="cluster",cov_kwds=cl)
    for k in ["log_length_z","has_image","verified","negative","extremity","sentiment_z","age_years_z"]:
        ci=m.conf_int().loc[k]; rows.append({"specification":lab,"N":int(m.nobs),"term":k,"IRR":np.exp(m.params[k]),"CI_low":np.exp(ci[0]),"CI_high":np.exp(ci[1]),"p":m.pvalues[k]})
out=pd.DataFrame(rows); out.to_csv(f"{R}/beauty_duplicate_sensitivity.csv",index=False)
print(out.pivot_table(index="term",columns="specification",values="IRR").round(3)); print(out.groupby("specification").N.first())
