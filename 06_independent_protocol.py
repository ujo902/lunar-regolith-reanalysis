"""
Independent flowing-hydrogen dataset (Allen et al. 1996): manuscript Section 4.9, Table 5 and Figure S1.

Allen et al. reduced 16 Apollo soils and 3 pyroclastic glasses in flowing H2 at 1050 C for 3 h and measured,
by Mossbauer spectroscopy, how each sample's iron was distributed among ilmenite, glass, olivine, pyroxene and
metal (12 soils). Their "Fe2+" column is elemental Fe (wt%), e.g. 10084: 12.6 wt% Fe = 16.2 wt% FeO.

Tests (leave one soil out, ordinary least squares with intercept, the form Allen et al. used):
  bulk Fe                       y = a + b*Fe
  measured ilmenite + other Fe  y = a + b*Fe_ilm + c*Fe_other
  measured ilmenite Fe only     y = a + b*Fe_ilm
for two responses: total oxygen yield (weight loss) and the yield Allen et al. attribute to FeO reduction.
The glasses are excluded, as in Allen et al.'s regression.

Also: the same soil (10084) under both protocols, and the measured ilmenite share of 10084 iron compared
with the share implied by assigning all of its TiO2 to ilmenite (the f = 1 phase proxy).

Outputs (outputs/tables): table5_independent_protocol.csv, independent_protocol_predictions.csv,
results_independent_protocol.json
Outputs (outputs/figures): figS1_independent_protocol.(png|pdf|svg|tiff)
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import common as C

FE_TO_FEO = 71.844 / 55.845
al = pd.read_csv(f"{C.DATA}/allen1996_flowing_h2.csv", dtype={"sample": str})
soils = al[al["type"] == "soil"].copy()
ms = soils.dropna(subset=["ilmenite_Fe_pct"]).copy()           # soils with Mossbauer phase data
# Iron basis. Allen et al.'s input is initial FERROUS Fe; their Mossbauer percentages are shares of ALL iron atoms,
# including pre-existing metal. To keep one denominator, the ilmenite share is renormalized to the ferrous phases:
#   share_ferrous = ilm / (ilm + glass + olivine + pyroxene) = ilm / (100 - metal)
#   Fe_ilm = Fe2+ x share_ferrous;   Fe_other = Fe2+ - Fe_ilm  (ferrous Fe in glass, olivine and pyroxene)
# The all-iron share (ilm / 100, i.e. ignoring the denominator mismatch) is kept as a sensitivity.
PHASES = ["ilmenite_Fe_pct", "glass_Fe_pct", "olivine_Fe_pct", "pyroxene_Fe_pct"]
ms["ilm_share_ferrous"] = ms.ilmenite_Fe_pct / ms[PHASES].sum(axis=1)
ms["Fe_ilm"] = ms.Fe2_wt_as_Fe * ms.ilm_share_ferrous
ms["Fe_other"] = ms.Fe2_wt_as_Fe - ms.Fe_ilm
ms["Fe_ilm_allFe"] = ms.Fe2_wt_as_Fe * ms.ilmenite_Fe_pct / 100
ms["Fe_other_allFe"] = ms.Fe2_wt_as_Fe - ms.Fe_ilm_allFe


def loo(X, y):
    p = np.zeros(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        p[i] = LinearRegression().fit(X[m], y[m]).predict(X[i:i + 1])[0]
    return p


SETS = {"Bulk Fe": ["Fe2_wt_as_Fe"], "Measured ilmenite Fe + other Fe": ["Fe_ilm", "Fe_other"],
        "Measured ilmenite Fe only": ["Fe_ilm"]}
RESP = {"total oxygen yield": "O_total_wt", "oxygen yield from FeO": "O_from_FeO_wt"}
rows, preds = [], {"sample": ms["sample"].values}
for rname, rcol in RESP.items():
    y = ms[rcol].values
    for sname, cols in SETS.items():
        X = ms[cols].values
        p = loo(X, y)
        preds[f"{rcol} | {sname}"] = p
        fit = LinearRegression().fit(X, y)
        rows.append({"response": rname, "predictors": sname, "n_soils": len(y),
                     "LOO_MAE_wt": float(np.mean(np.abs(p - y))),
                     "LOO_Q2": float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                     "coefficients_per_wt_Fe": "; ".join(f"{c}={v:.3f}" for c, v in zip(cols, fit.coef_)),
                     "intercept_wt": float(fit.intercept_)})
# sensitivity: all-iron shares
sens = []
for rname, rcol in RESP.items():
    y = ms[rcol].values
    for sname, cols in {"Measured ilmenite Fe + other Fe": ["Fe_ilm_allFe", "Fe_other_allFe"],
                        "Measured ilmenite Fe only": ["Fe_ilm_allFe"]}.items():
        p = loo(ms[cols].values, y)
        sens.append({"response": rname, "predictors": sname, "basis": "all-iron shares (sensitivity)",
                     "LOO_MAE_wt": float(np.mean(np.abs(p - y))),
                     "LOO_Q2": float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())})
pd.DataFrame(sens).to_csv(f"{C.TABLES}/independent_protocol_basis_sensitivity.csv", index=False)
t5 = pd.DataFrame(rows)
t5.to_csv(f"{C.TABLES}/table5_independent_protocol.csv", index=False)
pd.DataFrame(preds).to_csv(f"{C.TABLES}/independent_protocol_predictions.csv", index=False)

# all 16 soils, bulk Fe only (Allen et al.'s regression, reproduced)
fit16 = LinearRegression().fit(soils[["Fe2_wt_as_Fe"]].values, soils.O_total_wt.values)
p16 = loo(soils[["Fe2_wt_as_Fe"]].values, soils.O_total_wt.values)

# 10084 under both protocols, and its measured vs proxy ilmenite share
rec, par = C.load_records()
s10 = al[al["sample"] == "10084"].iloc[0]
y_static = float(rec.loc[rec.base_material == "10084", "O2_yield_wt"].mean())
F10, T10 = par.loc["10084"].FeO_wt, par.loc["10084"].TiO2_wt
proxy_share = min(F10, T10 * C.FEO_PER_TIO2) / F10           # share of total Fe the f = 1 proxy puts in ilmenite
meas_share = s10.ilmenite_Fe_pct / 100                         # share of total Fe in ilmenite (Mossbauer)
meas_share_ferrous = s10.ilmenite_Fe_pct / s10[PHASES].sum()                # renormalized to ferrous phases
res = {"n_soils_with_mossbauer": int(len(ms)),
       "allen_regression_all16": {"slope": float(fit16.coef_[0]), "intercept": float(fit16.intercept_),
                                  "r2": float(fit16.score(soils[["Fe2_wt_as_Fe"]].values, soils.O_total_wt.values)),
                                  "LOO_MAE": float(np.mean(np.abs(p16 - soils.O_total_wt.values)))},
       "basis_sensitivity": {f"{r['response']} | {r['predictors']}": {"MAE": r["LOO_MAE_wt"], "Q2": r["LOO_Q2"]} for r in sens},
       "table5": {f"{r.response} | {r.predictors}": {"MAE": r.LOO_MAE_wt, "Q2": r.LOO_Q2} for r in t5.itertuples()},
       "10084": {"flowing_1050C_yield": float(s10.O_total_wt), "static_1000C_yield": y_static,
                 "ratio": float(s10.O_total_wt / y_static),
                 "FeO_from_allen_Fe": float(s10.Fe2_wt_as_Fe * FE_TO_FEO), "FeO_sargeant": float(F10),
                 "proxy_ilmenite_share_of_Fe": float(proxy_share), "measured_ilmenite_share_of_Fe": float(meas_share),
                 "measured_ilmenite_share_of_ferrous_Fe": float(meas_share_ferrous),
                 "implied_f_total_Fe": float(meas_share / proxy_share),
                 "implied_f_ferrous_Fe": float(meas_share_ferrous / proxy_share)}}
json.dump(res, open(f"{C.TABLES}/results_independent_protocol.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- Figure S1
plt = C.style()
from matplotlib.lines import Line2D
fig, ax = plt.subplots(1, 2, figsize=(C.WIDTH["double"], 2.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
a = ax[0]
gl = al[al["type"] == "glass"]
xs = np.linspace(0, 19, 50)
a.plot(xs, fit16.intercept_ + fit16.coef_[0] * xs, color=C.COL["muted"], lw=1.0, ls=(0, (4, 2.5)))
a.scatter(soils.Fe2_wt_as_Fe, soils.O_total_wt, s=18, color=C.COL["lunar"], edgecolor="white", lw=0.5, zorder=3)
a.scatter(gl.Fe2_wt_as_Fe, gl.O_total_wt, s=18, facecolor="white", edgecolor=C.COL["lunar"], lw=0.9, zorder=3)
xf = float(par.loc["10084"].FeO_wt / FE_TO_FEO)
a.scatter([s10.Fe2_wt_as_Fe], [s10.O_total_wt], s=40, facecolor="none", edgecolor=C.COL["accent"], lw=1.2, zorder=4)
a.scatter([xf], [y_static], s=22, marker="s", color=C.COL["accent"], edgecolor="white", lw=0.5, zorder=4)
a.annotate("", xy=(xf, y_static + 0.12), xytext=(s10.Fe2_wt_as_Fe, s10.O_total_wt - 0.14),
           arrowprops=dict(arrowstyle="-|>", color=C.COL["accent"], lw=0.8, mutation_scale=7))
a.text(xf + 0.5, (y_static + s10.O_total_wt) / 2, f"10084: {s10.O_total_wt:.2f} vs {y_static:.2f} wt%\n(×{s10.O_total_wt / y_static:.1f})",
       fontsize=C.FS["tiny"], color=C.COL["accent"], va="center")
a.set(xlabel="Initial ferrous Fe (wt% Fe)", ylabel="Recovered oxygen (wt%)", xlim=(0, 19), ylim=(0, 5))
C.panel_title(a, "a", "Flowing H$_2$, 1050 °C (Allen et al.)")
a.legend(handles=[Line2D([], [], marker="o", ls="", color=C.COL["lunar"], ms=4, label="Apollo soils (16)"),
                  Line2D([], [], marker="o", ls="", mfc="white", mec=C.COL["lunar"], ms=4, label="Pyroclastic glasses"),
                  Line2D([], [], marker="s", ls="", color=C.COL["accent"], ms=4, label="10084, static 1000 °C (Sargeant et al.)")],
         loc="upper left", fontsize=C.FS["tiny"])
b = ax[1]
labels = list(SETS)
w = 0.36
for k, (rname, col) in enumerate([("total oxygen yield", C.COL["lunar"]), ("oxygen yield from FeO", C.COL["light"])]):
    v = [t5[(t5.response == rname) & (t5.predictors == s)].LOO_MAE_wt.iloc[0] for s in labels]
    yy = np.arange(len(labels)) + (k - 0.5) * w
    b.barh(yy, v, height=w, color=col, label=rname[0].upper() + rname[1:])
    for yv, val in zip(yy, v):
        b.text(val + 0.01, yv, f"{val:.3f}", va="center", fontsize=C.FS["tiny"])
b.set_yticks(range(len(labels))); b.set_yticklabels(["Bulk Fe", "Measured ilmenite Fe\n+ other Fe", "Measured ilmenite\nFe only"])
b.invert_yaxis(); b.set_xlim(0, 0.62); b.set_xlabel("Leave-one-soil-out MAE (wt% O)")
b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False); b.xaxis.grid(True, color=C.COL["grid"], lw=0.6)
C.panel_title(b, "b", f"Phase split adds little ({len(ms)} soils)")
b.legend(loc="upper right", fontsize=C.FS["tiny"])
fig.tight_layout(w_pad=1.5); C.save(fig, "figS1_independent_protocol"); plt.close(fig)
print("06_independent_protocol: done")
