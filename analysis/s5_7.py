import pandas as pd, numpy as np, warnings
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
CONT = ["log_length","age_years","sentiment","arousal","absolutist_rate"]
PRED = "log_length_z + extremity + negative + verified + has_image + age_years_z + sentiment_z + arousal_z + I(arousal_z**2) + two_sided + recommend + absolutist_rate_z"
INTER = " + verified:extremity + has_image:extremity"
def prep(CAT):
    d = pd.read_csv(f"outputs/{CAT}_features.csv", keep_default_na=False)
    d["arousal"] = pd.to_numeric(d["arousal"], errors="coerce")
    n0=len(d); d = d.dropna(subset=["arousal"]).copy()
    for c in CONT: d[c+"_z"] = (d[c]-d[c].mean())/d[c].std()
    return d, n0
def zero_share(m, kind, d):
    mu = m.predict(d)
    if kind=="poisson": return np.mean(np.exp(-mu))
    a = m.params["alpha"]; return np.mean((1+a*mu)**(-1/a))
def irr_table(m):
    p=m.params.drop("alpha",errors="ignore"); ci=m.conf_int().loc[p.index]
    return pd.DataFrame({"IRR":np.exp(p),"CI_low":np.exp(ci[0]),"CI_high":np.exp(ci[1]),"p":m.pvalues[p.index]})
allres={}
for CAT in ["All_Beauty","Electronics"]:
    d,n0 = prep(CAT); print(f"\n================ {CAT}: rows used {len(d)} of {n0} (dropped {n0-len(d)} no-arousal)")
    X = d[["log_length_z","extremity","negative","verified","has_image","age_years_z","sentiment_z","arousal_z","two_sided","recommend","absolutist_rate_z"]].assign(const=1)
    vif = pd.Series([variance_inflation_factor(X.values,i) for i in range(X.shape[1]-1)], index=X.columns[:-1]).round(2)
    print("VIF:", vif.to_dict())
    corr = X.drop(columns="const").corr().round(2); high=[(a,b,corr.loc[a,b]) for a in corr for b in corr if a<b and abs(corr.loc[a,b])>0.5]
    print("corr>|0.5|:", high)
    cl = {"groups": pd.factorize(d["parent_asin"])[0]}
    f = "helpful_vote ~ "+PRED+INTER
    po = smf.poisson(f, d).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds=cl)
    nbm = smf.negativebinomial(f, d)
    sp = np.append(po.params.values, 1.0)   # start NB from Poisson estimates, alpha=1 (default start diverges on Electronics)
    nb = nbm.fit(start_params=sp, disp=0, method="newton", maxiter=500, cov_type="cluster", cov_kwds=cl)
    print("NB converged:", nb.mle_retvals["converged"], "| Poisson converged:", po.mle_retvals["converged"])
    obs0=(d.helpful_vote==0).mean()
    fit = pd.DataFrame({"AIC":[po.aic,nb.aic],"BIC":[po.bic,nb.bic],"LogLik":[po.llf,nb.llf],
        "Pred_zero_%":[zero_share(po,"poisson",d)*100, zero_share(nb,"nb",d)*100],"Obs_zero_%":[obs0*100]*2},
        index=["Poisson","NegBin"]).round(1)
    print(fit); print("NB alpha:", round(nb.params["alpha"],3))
    t = pd.concat({"Poisson":irr_table(po),"NegBin":irr_table(nb)},axis=1).round(3)
    print(t.to_string())
    fit.to_csv(f"outputs/{CAT}_model_fit.csv"); t.to_csv(f"outputs/{CAT}_irr_table.csv")
    # Step 7 robustness
    cut = d.helpful_vote.quantile(0.9); d["highly_helpful"]=(d.helpful_vote>=cut).astype(int)
    print(f"\nStep 7: 90th pct cut-off = {cut:.0f} votes; share flagged = {d.highly_helpful.mean()*100:.1f}%")
    tr,te = train_test_split(d, test_size=0.3, random_state=14, stratify=d.highly_helpful)
    specs={"Full":PRED+INTER,"Length only":"log_length_z","At posting (no age)":PRED.replace(" + age_years_z","")+INTER}
    aucs={}
    for k,s in specs.items():
        lg = smf.logit("highly_helpful ~ "+s, tr).fit(disp=0, maxiter=200)
        aucs[k]=roc_auc_score(te.highly_helpful, lg.predict(te))
        if k=="Full":
            lgc = smf.logit("highly_helpful ~ "+s, d).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds=cl)
            ci=lgc.conf_int(); orr=pd.DataFrame({"OR":np.exp(lgc.params),"CI_low":np.exp(ci[0]),"CI_high":np.exp(ci[1]),"p":lgc.pvalues}).round(3)
            print(orr.to_string()); orr.to_csv(f"outputs/{CAT}_logit_or.csv")
    print("Test AUC:", {k:round(v,3) for k,v in aucs.items()})
    pd.Series(aucs).round(3).to_csv(f"outputs/{CAT}_auc.csv")
    allres[CAT]=(d,nb,po)
