import pandas as pd, numpy as np, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
CONT = ["log_length","age_years","sentiment","arousal","absolutist_rate"]
parts=[]
for CAT,h in [("All_Beauty",1),("Electronics",0)]:
    d = pd.read_csv(f"outputs/{CAT}_features.csv", keep_default_na=False)
    d["arousal"]=pd.to_numeric(d["arousal"],errors="coerce"); d=d.dropna(subset=["arousal"])
    d["hedonic"]=h; d["category"]=CAT; parts.append(d)
p = pd.concat(parts, ignore_index=True)
for c in CONT: p[c+"_z"]=(p[c]-p[c].mean())/p[c].std()
print("Pooled rows:", len(p), p.category.value_counts().to_dict())
base = "log_length_z + extremity + negative + verified + has_image + age_years_z + sentiment_z + arousal_z + I(arousal_z**2) + two_sided + recommend + absolutist_rate_z"
KEY = ["log_length_z","extremity","negative","verified","has_image","sentiment_z","arousal_z"]
f_add = "helpful_vote ~ hedonic + "+base
f_int = f_add + " + " + " + ".join(f"hedonic:{k}" for k in KEY)
cl={"groups":pd.factorize(p["parent_asin"])[0]}
res={}
for name,f in [("Additive",f_add),("Interaction",f_int)]:
    po=smf.poisson(f,p).fit(disp=0,maxiter=300)
    m=smf.negativebinomial(f,p)
    res[name]=m.fit(start_params=np.append(po.params.values,1.0),disp=0,method="newton",maxiter=500,cov_type="cluster",cov_kwds=cl)
    print(name,"converged",res[name].mle_retvals["converged"],"AIC",round(res[name].aic,1),"BIC",round(res[name].bic,1),"LL",round(res[name].llf,1))
lr = 2*(res["Interaction"].llf-res["Additive"].llf); from scipy.stats import chi2
print(f"LR test interactions: chi2={lr:.1f}, df={len(KEY)}, p={chi2.sf(lr,len(KEY)):.4g}")
m=res["Interaction"]
names=[n for n in m.params.index if n.startswith("hedonic:")]
R=np.zeros((len(names),len(m.params))); 
for i,n in enumerate(names): R[i,list(m.params.index).index(n)]=1
w=m.wald_test(R, scalar=True); print(f"Clustered Wald test (joint interactions): chi2={w.statistic:.1f}, p={w.pvalue:.4g}")
ci=m.conf_int(); P=m.params.drop("alpha")
tab=pd.DataFrame({"IRR":np.exp(P),"CI_low":np.exp(ci.loc[P.index,0]),"CI_high":np.exp(ci.loc[P.index,1]),"p":m.pvalues[P.index]}).round(3)
print(tab.to_string()); tab.to_csv("outputs/pooled_interaction_irr.csv")
# implied IRR in each product type (Electronics = reference; Beauty = main x interaction), delta-method CI
V=m.cov_params(); rows=[]
for k in KEY:
    b=m.params[k]; se=np.sqrt(V.loc[k,k]); rows.append({"Predictor":k,"Type":"Electronics (utilitarian)","IRR":np.exp(b),"lo":np.exp(b-1.96*se),"hi":np.exp(b+1.96*se)})
    ik=f"hedonic:{k}"; b2=b+m.params[ik]; se2=np.sqrt(V.loc[k,k]+V.loc[ik,ik]+2*V.loc[k,ik])
    rows.append({"Predictor":k,"Type":"Beauty (hedonic)","IRR":np.exp(b2),"lo":np.exp(b2-1.96*se2),"hi":np.exp(b2+1.96*se2),"p_diff":m.pvalues[ik]})
eff=pd.DataFrame(rows).round(3); print(eff.to_string()); eff.to_csv("outputs/pooled_effects_by_type.csv",index=False)
p.to_csv("outputs/pooled_model_data.csv",index=False,encoding="utf-8-sig")
