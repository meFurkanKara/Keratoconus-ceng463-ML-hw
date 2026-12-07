"""Assign every column of the keratoconus dataset to a category and device tier,
then drop constant and 'parallel' (redundant) columns, keeping one per group.

Categories (student's scheme):
  identity  - identifiers / metadata, never model inputs
  cheap     - measurable with a basic device (auto-keratometer, ultrasonic pachymeter)
  medium    - needs a Placido-disc corneal topographer (anterior surface maps)
  expensive - needs corneal tomography (posterior surface, pachymetry map, total power);
              also undocumented columns (conservative choice)
  score     - device diagnostic / screening outputs computed from measurements;
              'tier' column says which level of data the score is built on

Parallel columns: exact duplicates or |Pearson r| >= PARALLEL_R (linear rescalings,
same quantity exported twice). Within a parallel group the cheapest-tier column is
kept (ties: first in file order).

NOTE: correlation is computed on the full data here (exploratory). The modelling
pipeline recomputes redundancy on the training split only.
"""
import sys
import numpy as np
import pandas as pd

PARALLEL_R = 0.999
TIER_RANK = {"cheap": 0, "medium": 1, "expensive": 2}

src = sys.argv[1] if len(sys.argv) > 1 else "data/dataset.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "outputs/feature_groups.csv"
import os
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)   # create the output folder if it does not exist
df = pd.read_csv(src)
cols = list(df.columns)

cat, tier, note = {}, {}, {}


def put(names, c, t=None, n=""):
    for x in names:
        assert x in cols, x
        cat[x], tier[x], note[x] = c, t, n


def suf(names, s):
    return [x + s for x in names]


# ---------------- identity / metadata ----------------
put(["Unnamed: 0"], "identity", None, "row index in the original 12,242-eye database")
put(["idEye"], "identity", None, "patient number + eye (OD right / OS left)")
put(["En.Anterior."], "identity", None, "flag, always 'Enable'")
put(["AA", "AA.1", "AA.2", "AA.3", "AA.4", "AA.5",
     "AA.6mm..Anterior.", "AA.6mm..Posterior."], "identity", None,
    "analyzed area (% of map with valid data): measurement quality, not an eye property")
put(["Diameter"], "identity", None, "fitting diameter, constant")

# ---------------- central keratometry (4 maps) ----------------
K = ["Ks", "Ks.Axis", "Kf", "Kf.Axis", "AvgK", "CYL"]
put(K, "cheap", "cheap", "anterior keratometric K (auto-keratometer)")
put(["ACCP", "Ecc.9.0mm."], "medium", "medium", "anterior topography")
put(suf(K, ".1") + ["Ecc.9.0mm..1"], "cheap", "cheap",
    "anterior real power = same anterior curvature, different refractive index")
cat["Ecc.9.0mm..1"], tier["Ecc.9.0mm..1"] = "medium", "medium"
put(suf(K, ".2") + ["Ecc.9.0mm..2"], "expensive", "expensive", "posterior surface")
put(suf(K, ".3"), "expensive", "expensive", "total corneal power (needs posterior)")

# ---------------- central pachymetry ----------------
put(["Apex"], "cheap", "cheap", "central (apex) thickness (ultrasonic pachymeter)")
put(["Thinnest", "LocationX", "LocationY"], "expensive", "expensive",
    "thinnest point and its location (pachymetry map)")

# ---------------- Fourier analysis (8 maps) ----------------
F = ["Spherical", "Regular", "Regular.Axis", "Asymmetry", "Asymmetry.Axis", "HigherOrder"]
for s in ["", ".1", ".2", ".3"]:
    put(suf(F, s), "medium", "medium", "Fourier analysis, anterior surface")
for s in [".4", ".5"]:
    put(suf(F, s), "expensive", "expensive", "Fourier analysis, posterior surface")
for s in [".6", ".7"]:
    put(suf(F, s), "expensive", "expensive", "Fourier analysis, total power")
put(["X", "Y", "X.1", "Y.1", "X.2", "Y.2"], "expensive", "expensive",
    "undocumented reference positions (conservatively expensive)")

# ---------------- topographic indices (3 maps) ----------------
T = ["ApexK", "Ks.0mm.", "Ks.0mm..Axis", "Kf.0mm.", "Kf.0mm..Axis", "AvgK.0mm.", "CYL.0mm.",
     "Ks.6mm.", "Ks.6mm..Axis", "Kf.6mm.", "Kf.6mm..Axis", "AvgK.6mm.", "CYL.6mm.",
     "DSI.4mm.", "OSI.4mm.", "MS.Axis.4mm.", "DSI.5mm.", "OSI.5mm.", "MS.Axis.5mm.",
     "DSI.6mm.", "OSI.6mm.", "MS.Axis.6mm.", "DSI.9mm.", "OSI.9mm.", "MS.Axis.9mm.",
     "CSI", "SD_P.4mm.", "CV_P.4mm.", "ACP.3mm.", "SAI", "K.Max..8mm.", "K.Max..10mm."]
put(T + ["X.3", "Y.3", "X.4", "Y.4"], "medium", "medium", "topographic indices, anterior")
put(suf(T, ".1") + ["X.5", "Y.5", "X.6", "Y.6"], "expensive", "expensive",
    "topographic indices, posterior")
put(suf(T, ".2") + ["X.7", "Y.7", "X.8", "Y.8"], "expensive", "expensive",
    "topographic indices, total power")

# ---------------- steepest point ----------------
put(["Steepest", "X.9", "Y.9"], "medium", "medium", "steepest point, anterior")
put(["Steepest.1", "X.10", "Y.10"], "expensive", "expensive", "steepest point, posterior")

# ---------------- elevation (BFS) ----------------
E = ["BFS_R", "BFS_Ecc", "BFS_OffX", "BFS_OffY", "BFS_OffZ",
     "Highest.0mm.3mm.", "Highest.3mm.6mm.", "Highest.6mm.9mm.", "Highest.0mm.5mm.",
     "RMS_E.3mm.", "RMS_E.4mm.", "RMS_E.5mm.", "RMS_E.6mm.", "SR_E.4mm."]
put(E + ["X.11", "Y.11", "X.12", "Y.12", "X.13", "Y.13", "X.14", "Y.14"], "medium", "medium",
    "anterior elevation (Placido-derived elevation is approximate)")
put(suf(E, ".1") + ["X.15", "Y.15", "X.16", "Y.16", "X.17", "Y.17", "X.18", "Y.18"],
    "expensive", "expensive", "posterior elevation")

# ---------------- asphericity / height profile ----------------
H = ["Ecc.3mm.", "Ecc.4mm.", "Ecc.5mm.", "Ecc.6mm.", "Ecc.7mm.", "Ecc.8mm.", "Ecc.9mm.",
     "Ecc.12mm.", "Ecc.15mm.", "SR_H.3mm.", "SR_H.4mm.", "SR_H.5mm.", "SR_H.6mm.",
     "Avg_H.5mm.", "Avg_H.6mm.", "Avg_H.7mm.", "Avg_H.8mm.", "Avg_H.9mm.", "Avg_H.10mm."]
put(H, "medium", "medium", "asphericity / sagittal height, anterior")
put(suf(H, ".1"), "expensive", "expensive", "asphericity / sagittal height, posterior")

# ---------------- pachymetry map indices ----------------
put(["CSI_T", "SD_T.4mm.", "SD_T.5mm.", "SD_T.6mm.", "CV_T.4mm.", "CV_T.5mm.", "CV_T.6mm.",
     "PSI_SD.6mm.", "PSI_CV.6mm.", "Avg_T.6mm.", "Thickest", "LocationX.1", "LocationY.1",
     "Apex.1", "Thinnest.4mm.", "LocationX.2", "LocationY.2", "CSI_T.1", "SD_T.4mm..1",
     "CV_T.4mm..1", "Apex.2", "Thinnest.4mm..1", "LocationX.3", "LocationY.3", "CSI_T.2",
     "SD_T.4mm..2", "CV_T.4mm..2", "RMS_E.4mm..2", "SR_E.4mm..2"],
    "expensive", "expensive", "pachymetry map")

# ---------------- summary screen ----------------
put(["Sph..Keratometric.", "Reg..Keratometric.", "Asy..Keratometric.", "Hio..Keratometric."],
    "medium", "medium", "Fourier summary, anterior keratometric")
put(["Sph..Posterior.", "Reg..Posterior.", "Asy..Posterior.", "Hio..Posterior.",
     "Steepest.Posterior.", "Thinnest.1"], "expensive", "expensive", "summary, posterior / pachymetry")
put(["Score.Anterior."], "score", "medium", "keratoconus screening score, anterior surface")
put(["Score.Posterior."], "score", "expensive", "keratoconus screening score, posterior surface")

# ---------------- BFS fit / lens design ----------------
put(["BFS.Angle0.360.Dia4.9.Float.", "X.19", "Y.19", "Z", "LD8.5", "LD8.8", "LD9.4",
     "Height.Avg..Angle0.360.Dia8.FlatRate0.", "R.Angle0.360.Dia8.FlatRate0."],
    "medium", "medium", "anterior BFS fit / lens design parameters")
BF = ["BFS.1mm.", "BFS.2mm.", "BFS.3mm.", "BFS.4mm.", "BFS.5mm.", "BFS.6mm.", "BFS.7mm.", "BFS.8mm."]
put(BF, "medium", "medium", "best-fit sphere radius by diameter, anterior")
put(suf(BF, ".1"), "expensive", "expensive", "best-fit sphere radius by diameter, posterior")

# ---------------- Klyce-Maeda ----------------
put(["Ks.4", "Kf.4"], "cheap", "cheap", "classifier inputs (copies)")
put(["DSI", "OSI", "CSI.3"], "medium", "medium", "classifier inputs (copies)")
put(["KPI"], "score", "medium", "Klyce-Maeda Keratoconus Prediction Index: linear function of Ks, Kf, AA, DSI, OSI, CSI, SAI (R2 = 1.0 on the data)")
put(["KCI"], "score", "medium", "Klyce-Maeda Keratoconus Index: expert-system classifier (decision tree + KPI) on anterior topography")

# ---------------- screening module (thresholds verified on the data) ----------------
put(["Result"], "score", "medium", "0/1 Klyce-Maeda screening result; equals KCI > 0 in 3155 of 3162 eyes")
put(["MaxElv", "MinElv", "RangeElv"], "medium", "medium", "anterior elevation extremes")
put(["Result.1"], "score", "medium", "0/1: anterior elevation range RangeElv >= 30 um (exact threshold in data)")
put(["MaxElv.1", "MinElv.1", "RangeElv.1"], "expensive", "expensive", "posterior elevation extremes")
put(["Result.2"], "score", "expensive", "0/1: posterior elevation range RangeElv.1 >= 60 um (exact threshold in data)")
put(["Steepest.2"], "medium", "medium", "copy of Steepest")
put(["Result.3"], "score", "medium", "0/1: anterior steepest radius Steepest <= 7.0 mm (threshold in data)")
put(["Steepest.3"], "expensive", "expensive", "copy of Steepest.1")
put(["Result.4"], "score", "expensive", "0/1: posterior steepest radius Steepest.1 <= 5.6 mm (threshold in data)")
put(["LabelNum", "P_Contact"], "score", "medium",
    "anterior cone-region analysis: number of labelled steep regions / 0-1 flag (undocumented)")
put(["Steepest.4", "OffX", "OffY", "Area", "AvgRc"], "medium", "medium",
    "cone-region measurements, anterior (undocumented)")
put(["Result.5"], "score", "medium", "0/1 anterior cone-region result, driven mainly by Area (no single threshold)")
put(["LabelNum.1", "P_Contact.1"], "score", "expensive",
    "posterior cone-region analysis: number of labelled steep regions / 0-1 flag (undocumented)")
put(["Steepest.5", "OffX.1", "OffY.1", "Area.1", "AvgRc.1"], "expensive", "expensive",
    "cone-region measurements, posterior (undocumented)")
put(["Result.6"], "score", "expensive", "0/1 posterior cone-region result, driven mainly by Area.1 (no single threshold)")

# ---------------- meridional pachymetry ----------------
put(["Apex.3"], "cheap", "cheap", "copy of Apex")
put(["X0deg", "X45deg", "X90deg", "X135deg", "X180deg", "X225deg", "X270deg", "X315deg",
     "X0deg.1", "X45deg.1", "X90deg.1", "X135deg.1", "X180deg.1"],
    "expensive", "expensive", "thickness along meridians (pachymetry map)")

# ---------------- aberrations ----------------
A = ["coma", "coma.axis", "SA.C40.", "S35.coma.like.", "S46.sph..like.", "HOAs.S3456."]
for s in ["", ".1"]:
    put(suf(A, s), "medium", "medium", "corneal aberrations, anterior surface")
for s in [".2", ".3"]:
    put(suf(A, s), "expensive", "expensive", "corneal aberrations, posterior surface")
for s in [".4", ".5"]:
    put(suf(A, s), "expensive", "expensive", "corneal aberrations, total")

# ---------------- ESI ----------------
put(["ESI.Anterior."], "score", "medium",
    "CASIA Ectasia Screening Index, anterior surface (proprietary algorithm)")
put(["ESI.Posterior."], "score", "expensive",
    "CASIA Ectasia Screening Index, posterior surface (proprietary algorithm)")

missing = [c for c in cols if c not in cat]
assert not missing, missing

# ================= constants and parallel groups =================
res = pd.DataFrame({"column": cols,
                    "category": [cat[c] for c in cols],
                    "tier": [tier[c] for c in cols],
                    "note": [note[c] for c in cols]})
res["position"] = range(1, len(cols) + 1)
res["constant"] = [df[c].nunique() == 1 for c in cols]

cand = [c for c in cols if cat[c] != "identity" and not df[c].nunique() == 1]
X = df[cand]
parent = {c: c for c in cand}


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


corr = X.corr().abs().to_numpy()
for i in range(len(cand)):
    for j in range(i + 1, len(cand)):
        same = X.iloc[:, i].equals(X.iloc[:, j])
        if same or corr[i, j] >= PARALLEL_R:
            parent[find(cand[j])] = find(cand[i])

groups = {}
for c in cand:
    groups.setdefault(find(c), []).append(c)

keep_of = {}
for members in groups.values():
    best = min(members, key=lambda m: (TIER_RANK.get(tier[m], 3), cols.index(m)))
    for m in members:
        keep_of[m] = best

res["parallel_group"] = [", ".join(groups[find(c)]) if c in keep_of and len(groups[find(c)]) > 1 else ""
                         for c in cols]
res["kept_as"] = [keep_of.get(c, "") for c in cols]


def status(row):
    if row["category"] == "identity":
        return "identity"
    if row["constant"]:
        return "dropped: constant"
    if row["kept_as"] != row["column"]:
        return f"dropped: parallel to {row['kept_as']}"
    return "kept"


res["status"] = res.apply(status, axis=1)
res.to_csv(out, index=False)

kept = res[res.status == "kept"]
print(f"PARALLEL_R = {PARALLEL_R}")
print("all columns:", len(res))
print(res.status.str.split(":").str[0].value_counts().to_string())
print("\nkept by category:")
print(kept.category.value_counts().reindex(["cheap", "medium", "expensive", "score"]).to_string())
print("\nscores by tier:")
print(kept[kept.category == "score"].groupby("tier")["column"].apply(list).to_string())
print("\ncheap kept:", kept[kept.category == "cheap"].column.tolist())
print("\nmulti-member parallel groups:")
for root, m in groups.items():
    if len(m) > 1:
        print("  keep", keep_of[m[0]], "<-", [x for x in m if x != keep_of[m[0]]])
