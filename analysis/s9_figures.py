import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; from matplotlib.ticker import NullFormatter
import statsmodels.formula.api as smf, warnings
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
warnings.filterwarnings("ignore")
C = {"All_Beauty":"#257de0","Electronics":"#f47230"}; LAB={"All_Beauty":"Beauty (hedonic)","Electronics":"Electronics (utilitarian)"}
TXT="#191919"; SUB="#666666"; GRID="#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":SUB,"axes.labelcolor":TXT,"xtick.color":SUB,"ytick.color":SUB,
    "axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":11,"axes.titleweight":"bold","axes.titlelocation":"left","legend.frameon":False})
def grid(a,axis="y"): a.grid(axis=axis,color=GRID,lw=0.8); a.set_axisbelow(True)
F={c:pd.read_csv(f"outputs/{c}_features.csv",keep_default_na=False) for c in C}
for c in F:
    for v in ["helpful_vote","word_count","verified","has_image","age_years","sentiment","rating"]: F[c][v]=pd.to_numeric(F[c][v],errors="coerce")
W=0.38
# Fig 1 helpful vote distribution
fig,a=plt.subplots(figsize=(8,4))
for i,c in enumerate(C):
    v=F[c].helpful_vote.clip(upper=10).value_counts(normalize=True).sort_index()*100
    a.bar(v.index+(i-0.5)*W, v.values, W-0.04, color=C[c], label=LAB[c])
a.set_xticks(range(11),[str(i) for i in range(10)]+["10+"]); a.set_xlabel("Helpful votes received"); a.set_ylabel("% of reviews")
a.set_title("Most reviews never receive a helpful vote"); grid(a); a.legend()
for i,c in enumerate(C): a.text(0+(i-0.5)*W,(F[c].helpful_vote==0).mean()*100+1,f"{(F[c].helpful_vote==0).mean()*100:.1f}%",ha="center",fontsize=9,color=TXT)
fig.tight_layout(); fig.savefig("outputs/fig1_vote_distribution.png",dpi=200); plt.close()
# Fig 2 first look (Cell 8 equivalent, both categories)
fig,ax=plt.subplots(2,2,figsize=(11,7.5))
def share(f,by): return f.assign(any=100*(f.helpful_vote>0)).groupby(by,observed=True)["any"].mean()
specs=[("By review length (words)",lambda f:share(f,pd.cut(f.word_count,[0,10,25,50,100,np.inf],labels=["1-10","11-25","26-50","51-100","100+"]))),
 ("By star rating",lambda f:share(f,f.rating.astype(int))),
 ("By trust cue",lambda f:pd.Series({"Not verified":share(f,"verified")[0],"Verified":share(f,"verified")[1],"No image":share(f,"has_image")[0],"Has image":share(f,"has_image")[1]})),
 ("By review age (years)",lambda f:share(f,pd.cut(f.age_years,[-0.01,1,2,4,8,np.inf],labels=["<1","1-2","2-4","4-8","8+"])))]
for a,(t,fn) in zip(ax.flat,specs):
    for i,c in enumerate(C):
        s=fn(F[c]); x=np.arange(len(s)); a.bar(x+(i-0.5)*W,s.values,W-0.04,color=C[c],label=LAB[c])
    a.set_xticks(x,[str(k) for k in s.index]); a.set_title(t); a.set_ylabel("% with ≥1 helpful vote"); grid(a)
ax[0,0].legend(); fig.suptitle("Share of reviews with at least one helpful vote, one variable at a time",x=0.01,ha="left",fontweight="bold")
fig.tight_layout(); fig.savefig("outputs/fig2_first_look.png",dpi=200); plt.close()
# Fig 3 IRR forest per category (NB)
LBL={"log_length_z":"Review length (log, +1 SD)","extremity":"Rating extremity (+1 step)","negative":"Negative review (1–2★)","verified":"Verified purchase","has_image":"Has image",
 "age_years_z":"Review age (+1 SD)","sentiment_z":"Sentiment (+1 SD)","arousal_z":"Arousal (+1 SD)","I(arousal_z ** 2)":"Arousal²","two_sided":"Two-sided (pros & cons)",
 "recommend":"Explicit recommendation","absolutist_rate_z":"Absolutist words (+1 SD)","verified:extremity":"Verified × extremity","has_image:extremity":"Image × extremity"}
fig,a=plt.subplots(figsize=(8.5,6.5)); keys=list(LBL)[::-1]; y=np.arange(len(keys))
for i,c in enumerate(C):
    t=pd.read_csv(f"outputs/{c}_irr_table.csv",header=[0,1],index_col=0)["NegBin"].loc[keys]
    yy=y+(i-0.5)*0.32; sig=t.p<0.05
    a.hlines(yy,t.CI_low,t.CI_high,color=C[c],lw=2)
    a.scatter(t.IRR[sig],yy[sig],s=46,color=C[c],zorder=3,edgecolor="white",linewidth=1.5,label=LAB[c]+" (p<.05 filled)")
    a.scatter(t.IRR[~sig],yy[~sig],s=46,facecolor="white",edgecolor=C[c],linewidth=1.8,zorder=3)
a.axvline(1,color=SUB,lw=1,ls="--"); a.set_xscale("log"); a.set_xticks([0.5,0.75,1,1.5,2,3,4]); a.set_xticklabels(["0.5","0.75","1","1.5","2","3","4"]); a.xaxis.set_minor_formatter(NullFormatter())
a.set_yticks(y,[LBL[k] for k in keys]); a.set_xlabel("Incidence rate ratio (log scale)  ← fewer votes | more votes →"); grid(a,"x")
a.set_title("Negative Binomial IRRs with 95% CI (clustered by product)"); a.legend(loc="upper center",bbox_to_anchor=(0.4,-0.09),ncol=2,fontsize=8.5)
fig.tight_layout(); fig.savefig("outputs/fig3_irr_forest.png",dpi=200); plt.close()
# Fig 4 pooled effects by product type
e=pd.read_csv("outputs/pooled_effects_by_type.csv"); keys=["log_length_z","has_image","verified","negative","extremity","sentiment_z","arousal_z"][::-1]
fig,a=plt.subplots(figsize=(8.5,5)); y=np.arange(len(keys))
for i,(c,ty) in enumerate([("All_Beauty","Beauty (hedonic)"),("Electronics","Electronics (utilitarian)")]):
    t=e[e.Type==ty].set_index("Predictor").loc[keys]; yy=y+(0.5-i)*0.32
    a.hlines(yy,t.lo,t.hi,color=C[c],lw=2); a.scatter(t.IRR,yy,s=50,color=C[c],edgecolor="white",linewidth=1.5,zorder=3,label=ty)
pdiff=e[e.Type=="Beauty (hedonic)"].set_index("Predictor").p_diff
a.set_yticks(y,[LBL[k]+("  *" if pdiff[k]<0.05 else "") for k in keys]); a.axvline(1,color=SUB,lw=1,ls="--"); a.set_xscale("log")
a.set_xticks([0.5,0.75,1,1.5,2,3,4]); a.set_xticklabels(["0.5","0.75","1","1.5","2","3","4"]); a.xaxis.set_minor_formatter(NullFormatter()); grid(a,"x")
a.set_xlabel("Implied IRR from pooled interaction model (log scale)"); a.legend(loc="lower right")
a.set_title("Same cue, different payoff by product type  (* interaction p<.05)")
fig.tight_layout(); fig.savefig("outputs/fig4_pooled_by_type.png",dpi=200); plt.close()
# Fig 5 ROC
PRED="log_length_z + extremity + negative + verified + has_image + age_years_z + sentiment_z + arousal_z + I(arousal_z**2) + two_sided + recommend + absolutist_rate_z + verified:extremity + has_image:extremity"
fig,ax=plt.subplots(1,2,figsize=(10,4.4))
for a,c in zip(ax,C):
    d=F[c].copy(); d["arousal"]=pd.to_numeric(d.arousal,errors="coerce"); d=d.dropna(subset=["arousal"])
    for v in ["log_length","age_years","sentiment","arousal","absolutist_rate"]: d[v]=pd.to_numeric(d[v]); d[v+"_z"]=(d[v]-d[v].mean())/d[v].std()
    d["hh"]=(d.helpful_vote>=d.helpful_vote.quantile(.9)).astype(int)
    tr,te=train_test_split(d,test_size=.3,random_state=14,stratify=d.hh)
    for s,nm,ls in [(PRED,"Full model","-"),("log_length_z","Length only","--")]:
        pr=smf.logit("hh ~ "+s,tr).fit(disp=0).predict(te); fpr,tpr,_=roc_curve(te.hh,pr)
        a.plot(fpr,tpr,color=C[c],lw=2,ls=ls,label=f"{nm} (AUC {roc_auc_score(te.hh,pr):.3f})")
    a.plot([0,1],[0,1],color=GRID,lw=1); a.set_title(LAB[c]); a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate"); a.legend(loc="lower right",fontsize=9); grid(a,"both")
fig.suptitle("Classifying 'highly helpful' reviews (≥90th percentile), 30% test set",x=0.01,ha="left",fontweight="bold")
fig.tight_layout(); fig.savefig("outputs/fig5_roc.png",dpi=200); plt.close()
print("figures done")
