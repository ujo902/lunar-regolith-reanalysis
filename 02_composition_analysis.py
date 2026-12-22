"""
Compositional analysis of the 22-entry catalogue: manuscript Sections 4.6-4.7 and Figure 3.

Outputs (outputs/tables): composition_auc_sensitivity.csv, simulant_fidelity_counts.csv,
simulant_nearest_lunar.csv, pca_loadings.csv, results_composition.json
Outputs (outputs/figures): fig3_composition.(png|pdf)
"""
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score
import common as C

cat = C.load_catalogue()
is_avg = cat["name"].str.contains("avg").values
lun = (cat["class"] == "lunar").values


def loo_auc(Z, yc):
    pr = np.zeros(len(yc))
    for tr, te in LeaveOneOut().split(Z):
        pr[te] = LogisticRegression(C=0.5, max_iter=5000).fit(Z[tr], yc[tr]).predict_proba(Z[te])[:, 1]
    return roc_auc_score(yc, pr)


def fidelity_count(Z, lunar):
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    li = np.where(lunar)[0]; si = np.where(~lunar)[0]
    ll = D[np.ix_(li, li)][np.triu_indices(len(li), 1)]
    med = np.median(ll)
    nearest = D[np.ix_(si, li)].min(axis=1)
    return int((nearest < med).sum()), med, nearest, D


rows, fid_rows = [], []
for zero in (0.005, 0.01, 0.05, 0.10):
    for na in (True, False):
        for avg in (True, False):
            ox = C.OX7 if na else [o for o in C.OX7 if o != "Na2O"]
            keep = np.ones(len(cat), bool) if avg else ~is_avg
            Z = C.clr(cat[keep], ox, zero).values
            rows.append({"zero_replacement_wt": zero, "Na2O_included": na, "regional_averages_included": avg,
                         "AUC_LOO": loo_auc(Z, lun[keep].astype(int))})
            n, med, _, _ = fidelity_count(Z, lun[keep])
            fid_rows.append({"zero_replacement_wt": zero, "Na2O_included": na, "regional_averages_included": avg,
                             "simulants_below_median_lunar_distance": n, "median_lunar_lunar_distance": med})
auc = pd.DataFrame(rows); fid = pd.DataFrame(fid_rows)
auc.to_csv(f"{C.TABLES}/composition_auc_sensitivity.csv", index=False)
fid.to_csv(f"{C.TABLES}/simulant_fidelity_counts.csv", index=False)

# provenance sensitivity (Section 4.6): the compiled LMS-1 row (APL 2021 analysis, via the NASA simulant guide)
# differs strongly from the manufacturer's XRF analysis, so the analysis is repeated (i) without LMS-1 and
# (ii) with LMS-1 and LHS-1 replaced by the manufacturer analyses. CLR is scale-invariant, so no renormalization.
man = pd.read_csv(f"{C.DATA}/manufacturer_simulant_analyses.csv").set_index("name")
variants = {"compiled catalogue (nominal)": cat.copy(),
            "LMS-1 excluded": cat[cat["name"] != "LMS-1"].reset_index(drop=True)}
rep = cat.copy()
for nm in man.index:
    rep.loc[rep["name"] == nm, C.OX7] = man.loc[nm, C.OX7].values
variants["LMS-1 and LHS-1 from manufacturer XRF"] = rep
prov = []
for label, cv in variants.items():
    lv = (cv["class"] == "lunar").values; av = cv["name"].str.contains("avg").values
    row = {"catalogue_variant": label, "n_simulants": int((~lv).sum()),
           "min_simulant_Na2O": cv.loc[~lv, "Na2O"].min(), "max_lunar_Na2O": cv.loc[lv, "Na2O"].max()}
    for na in (True, False):
        for avg in (True, False):
            ox = C.OX7 if na else [o for o in C.OX7 if o != "Na2O"]
            keep = np.ones(len(cv), bool) if avg else ~av
            Zv = C.clr(cv[keep], ox, 0.05).values
            tag = ("with" if na else "without") + "_Na2O_" + ("with" if avg else "without") + "_averages"
            row[f"AUC_{tag}"] = loo_auc(Zv, lv[keep].astype(int))
            row[f"fidelity_count_{tag}"] = fidelity_count(Zv, lv[keep])[0]
    prov.append(row)
prov = pd.DataFrame(prov)
# how far apart are the two LMS-1 analyses, compared with distances between different simulants?
Zc = C.clr(cat, C.OX7, 0.05).values; si = np.where(~lun)[0]
Ds = np.sqrt(((Zc[si][:, None] - Zc[si][None]) ** 2).sum(-1))[np.triu_indices(len(si), 1)]
d_lms = float(np.linalg.norm(C.clr(cat[cat["name"] == "LMS-1"], C.OX7, 0.05).values
                             - C.clr(rep[rep["name"] == "LMS-1"], C.OX7, 0.05).values))
lms_gap = {"aitchison_distance_compiled_vs_manufacturer": d_lms,
           "median_simulant_pair_distance": float(np.median(Ds)),
           "fraction_of_simulant_pairs_closer": float((Ds < d_lms).mean())}
prov.to_csv(f"{C.TABLES}/composition_provenance_sensitivity.csv", index=False)

# nominal configuration: 7 oxides, zero 0.05, all entries
Zdf = C.clr(cat, C.OX7, 0.05); Z = Zdf.values
pca = PCA(2).fit(Z - Z.mean(axis=0)); P = pca.transform(Z - Z.mean(axis=0))
pd.DataFrame(pca.components_.T, index=C.OX7, columns=["PC1", "PC2"]).to_csv(f"{C.TABLES}/pca_loadings.csv")
n, med, nearest, D = fidelity_count(Z, lun)
li = np.where(lun)[0]
near = pd.DataFrame({"simulant": cat.loc[~lun, "name"].values, "nearest_lunar": cat.loc[li[D[np.ix_(np.where(~lun)[0], li)].argmin(axis=1)], "name"].values,
                     "aitchison_distance": nearest, "below_median_lunar_distance": nearest < med})
near.sort_values("aitchison_distance").to_csv(f"{C.TABLES}/simulant_nearest_lunar.csv", index=False)

nom = auc[(auc.zero_replacement_wt == 0.05)]
res = {"PCA_variance_pct": (100 * pca.explained_variance_ratio_).round(1).tolist(),
       "Na2O_range_simulants": [cat.loc[~lun, "Na2O"].min(), cat.loc[~lun, "Na2O"].max()],
       "Na2O_range_lunar": [cat.loc[lun, "Na2O"].min(), cat.loc[lun, "Na2O"].max()],
       "AUC_nominal": float(nom[(nom.Na2O_included) & (nom.regional_averages_included)].AUC_LOO.iloc[0]),
       "AUC_no_Na": float(nom[(~nom.Na2O_included) & (nom.regional_averages_included)].AUC_LOO.iloc[0]),
       "AUC_no_Na_no_avg": float(nom[(~nom.Na2O_included) & (~nom.regional_averages_included)].AUC_LOO.iloc[0]),
       "AUC_no_Na_no_avg_range_over_zero_replacement": [auc[(~auc.Na2O_included) & (~auc.regional_averages_included)].AUC_LOO.min(),
                                                         auc[(~auc.Na2O_included) & (~auc.regional_averages_included)].AUC_LOO.max()],
       "fidelity_counts_nominal_zero": fid[fid.zero_replacement_wt == 0.05].set_index(["Na2O_included", "regional_averages_included"])
           .simulants_below_median_lunar_distance.rename(index=str).to_dict(),
       "provenance_sensitivity": prov.set_index("catalogue_variant").to_dict("index"), "LMS1_analysis_gap": lms_gap,
       "fidelity_counts_constant_over_zero_replacement": bool(fid.groupby(["Na2O_included", "regional_averages_included"])
           .simulants_below_median_lunar_distance.nunique().max() == 1)}
res["fidelity_counts_nominal_zero"] = {str(k): int(v) for k, v in res["fidelity_counts_nominal_zero"].items()}
json.dump(res, open(f"{C.TABLES}/results_composition.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- Figure 3
plt = C.style()
from matplotlib.lines import Line2D
fig, ax = plt.subplots(1, 2, figsize=(C.WIDTH["double"], 3.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
a = ax[0]
mk = {"highland": "o", "low-Ti mare": "s", "high-Ti mare": "D", "mare-highland mix": "^"}
for i, r in cat.iterrows():
    c = C.COL["lunar"] if r["class"] == "lunar" else C.COL["terrestrial"]
    a.scatter(P[i, 0], P[i, 1], marker=mk[r.terrain], s=22, color=c, edgecolor="white", lw=0.5, zorder=3)
L = pca.components_
LEADER = {"SiO2": (-0.25, -0.85), "CaO": (-1.3, -0.15), "Al2O3": (-1.55, -0.85)}  # label positions in PC units
sc = 0.85 * min(np.abs(P[:, 0]).max() / np.abs(L[0]).max(), np.abs(P[:, 1]).max() / np.abs(L[1]).max())
for j, o in enumerate(C.OX7):
    vx, vy = L[0, j] * sc, L[1, j] * sc
    a.annotate("", xy=(vx, vy), xytext=(0, 0),
               arrowprops=dict(arrowstyle="-|>", color=C.COL["accent"], lw=0.8, mutation_scale=7, shrinkA=0, shrinkB=0))
    lab = o.replace("2", "$_2$").replace("3", "$_3$")
    if o in LEADER:   # crowded short arrows: label placed clear of the points, joined by a thin leader line
        a.annotate(lab, xy=(vx, vy), xytext=LEADER[o], color=C.COL["accent"], fontsize=C.FS["tiny"], ha="center",
                   va="center", arrowprops=dict(arrowstyle="-", color=C.COL["accent"], lw=0.4, shrinkA=2, shrinkB=1))
    else:
        a.text(vx * 1.13, vy * 1.13, lab, color=C.COL["accent"], fontsize=C.FS["tiny"], ha="center", va="center")
xs_all = np.r_[P[:, 0], L[0] * sc * 1.2]; ys_all = np.r_[P[:, 1], L[1] * sc * 1.2]
pad_x, pad_y = 0.08 * np.ptp(xs_all), 0.1 * np.ptp(ys_all)
a.set_xlim(xs_all.min() - pad_x, xs_all.max() + pad_x); a.set_ylim(ys_all.min() - pad_y, ys_all.max() + pad_y * 3.2)
a.axhline(0, color=C.COL["grid"], lw=0.6, zorder=0); a.axvline(0, color=C.COL["grid"], lw=0.6, zorder=0)
v = res["PCA_variance_pct"]
a.set(xlabel=f"PC1 ({v[0]:.0f}% of variance)", ylabel=f"PC2 ({v[1]:.0f}% of variance)")
C.panel_title(a, "a", "Seven-oxide CLR principal components")
h = [Line2D([], [], marker="o", ls="", color=C.COL["lunar"], ms=4, label="Lunar reference"),
     Line2D([], [], marker="o", ls="", color=C.COL["terrestrial"], ms=4, label="Simulant")]
h += [Line2D([], [], marker=m, ls="", color=C.COL["muted"], mfc="none", ms=4, label=t) for t, m in mk.items()]
a.legend(handles=h, loc="upper left", ncol=3, fontsize=C.FS["tiny"], columnspacing=1.0, handletextpad=0.3)
b = ax[1]
srt = cat.assign(lunar=lun).sort_values(["lunar", "Na2O"])
yy = np.arange(len(srt))
b.hlines(yy, 0, srt["Na2O"], color=C.COL["grid"], lw=1.2)
b.scatter(srt["Na2O"], yy, c=[C.COL["lunar"] if l else C.COL["terrestrial"] for l in srt["lunar"]],
          marker="o", s=16, zorder=3, edgecolor="white", lw=0.4)
nl = int((~srt["lunar"]).sum())
b.axhline(nl - 0.5, color=C.COL["muted"], lw=0.6, ls=(0, (3, 2)))
b.legend(handles=[Line2D([], [], marker="o", ls="", color=C.COL["lunar"], ms=4, label="Lunar reference"),
                  Line2D([], [], marker="o", ls="", color=C.COL["terrestrial"], ms=4, label="Simulant")],
         loc="lower right", fontsize=C.FS["tiny"])
b.set_yticks(yy); b.set_yticklabels(srt["name"].str.replace(" (lunar meteorite)", "*", regex=False), fontsize=C.FS["tiny"])
b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False)
b.set_xlabel("Na$_2$O (wt%)"); b.set_xlim(0, 3.8); b.set_ylim(-0.7, len(srt) - 0.3)
C.panel_title(b, "b", "Sodium in references and simulants")
fig.tight_layout(w_pad=1.5); C.save(fig, "fig3_composition"); plt.close(fig)
print("02_composition_analysis: done")
