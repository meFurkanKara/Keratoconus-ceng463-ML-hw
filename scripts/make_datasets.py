"""Build the two modelling datasets from the raw CSV.

Inputs : data/dataset.csv (raw), outputs/feature_groups.csv (column classification)
Outputs: data/processed/cheap.csv         -> 7 cheap-tier features
         data/processed/cheap_medium.csv  -> cheap + medium-tier features

Both files have the same rows in the same order and the same leading columns:
  idEye           eye identifier (not a feature)
  esi_post_class  classification target (Q1, Q2, Q4, Q5), from ESI.Posterior:
                  0 = normal (0-4), 1 = forme fruste (5-29), 2 = keratoconus (>=30)
  score_post      regression target (Q3) = Score.Posterior.
followed by the feature columns. No other score/diagnostic column is included.
"""
import os
import sys
import pandas as pd

raw = sys.argv[1] if len(sys.argv) > 1 else "data/dataset.csv"
groups = sys.argv[2] if len(sys.argv) > 2 else "outputs/feature_groups.csv"
outdir = sys.argv[3] if len(sys.argv) > 3 else "data/processed"
os.makedirs(outdir, exist_ok=True)

df = pd.read_csv(raw)
g = pd.read_csv(groups)
kept = g[g["status"] == "kept"]
cheap = kept.loc[kept["category"] == "cheap", "column"].tolist()
medium = kept.loc[kept["category"] == "medium", "column"].tolist()

esi = df["ESI.Posterior."]
cls = pd.cut(esi, bins=[-1, 4, 29, 100], labels=[0, 1, 2]).astype(int)
base = pd.DataFrame({"idEye": df["idEye"], "esi_post_class": cls,
                     "score_post": df["Score.Posterior."]})

sets = {"cheap": cheap, "cheap_medium": cheap + medium}
for name, cols in sets.items():
    out = pd.concat([base, df[cols]], axis=1)
    path = os.path.join(outdir, f"{name}.csv")
    out.to_csv(path, index=False)
    print(f"{path}: {out.shape[0]} rows, {len(cols)} features")

print("class counts:", base["esi_post_class"].value_counts().sort_index().to_dict())
