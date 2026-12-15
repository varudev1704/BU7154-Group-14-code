# Step 4: build the brief's variables (replicates course Cell 7 exactly)
import pandas as pd, numpy as np, re, time
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
w = pd.read_excel("data/Warriner_VAD_Lexicon.xlsx")
arousal = dict(zip(w["Word"].astype(str).str.lower(), w["A.Mean.Sum"]))
vader = SentimentIntensityAnalyzer()
def mean_arousal(text):
    s = [arousal[x] for x in re.findall(r"[a-z']+", text.lower()) if x in arousal]
    return np.mean(s) if s else np.nan
FEATURES = ["helpful_vote","word_count","log_length","rating","extremity","negative",
            "verified","has_image","age_years","sentiment","arousal"]
for CAT in ["All_Beauty","Electronics"]:
    df = pd.read_csv(f"data/{CAT}_sample_20000.csv", keep_default_na=False)
    df["helpful_vote"] = df["helpful_vote"].astype(int)
    df["text"] = df["text"].str.replace(r"<br\s*/?>", " ", regex=True)
    df["word_count"] = df["text"].str.split().str.len()
    df["log_length"] = np.log1p(df["word_count"])
    df["rating"] = df["rating"].astype(float)
    df["extremity"] = (df["rating"]-3).abs()
    df["negative"] = (df["rating"]<=2).astype(int)
    df["verified"] = df["verified_purchase"].astype(str).str.lower().eq("true").astype(int)
    df["has_image"] = (df["images"].astype(str).str.strip()!="[]").astype(int)
    ts = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms")
    df["age_years"] = (ts.max()-ts).dt.days/365.25
    t0=time.time()
    df["sentiment"] = df["text"].apply(lambda s: vader.polarity_scores(s)["compound"])
    df["arousal"] = df["text"].apply(mean_arousal)
    print(f"\n===== {CAT}  (scored in {time.time()-t0:.0f}s)")
    print("Rows:", len(df), "| no arousal score:", df["arousal"].isna().sum(),
          f"({df['arousal'].isna().mean()*100:.2f}%)")
    hv=df["helpful_vote"]; print(f"helpful_vote mean={hv.mean():.3f} var={hv.var():.2f} ratio={hv.var()/hv.mean():.1f} max={hv.max()} zero={ (hv==0).mean()*100:.1f}%")
    print("Products:", df["parent_asin"].nunique(), "| newest review:", ts.max().date(), "| oldest:", ts.min().date())
    print(df[FEATURES].describe().T[["mean","std","min","50%","max"]].round(2))
    df.to_csv(f"outputs/{CAT}_features.csv", index=False, encoding="utf-8-sig")
