"""
Reduction-yield models: manuscript Tables 2 and 3, Sections 4.1-4.5 and 4.8, Figures 1 and 2.

Outputs (outputs/tables): table2_model_performance.csv, table3_lunar_signed_errors.csv,
transfer_test.csv, mixture_departures.csv, m4_nominal_fit.csv, bootstrap_summary.csv,
allocation_grid.csv, screening_scenarios.csv, fold_predictions.csv
Outputs (outputs/figures): fig1_observed_yields.(png|pdf), fig2_model_errors.(png|pdf)
"""
import json
import numpy as np
import pandas as pd
import common as C

rec, par = C.load_records()
y = rec["O2_yield_wt"].values
lunar = (rec["origin"] == "lunar").values
g = rec["composition_group"].values
out = {}

# ---------------------------------------------------------------- Table 2 and fold predictions
rows, folds = [], {"record_id": rec["record_id"], "sample": rec["sample"], "measured": y}
for m in C.ORDER:
    p = C.loco_predictions(m, rec, par)
    folds[m] = p
    rows.append({"model": C.MODEL_LABELS[m], "fitted_parameters": C.N_PARAMS[m], "trees": C.N_TREES[m], **C.metrics(rec, p)})
t2 = pd.DataFrame(rows).astype({"fitted_parameters": "Int64", "trees": "Int64"})
t2.to_csv(f"{C.TABLES}/table2_model_performance.csv", index=False)
pd.DataFrame(folds).to_csv(f"{C.TABLES}/fold_predictions.csv", index=False)

# ---------------------------------------------------------------- transfer test
tr_rows = {}
for m in ["M1", "M2", "M3", "M6"]:
    pt = C.transfer_predictions(m, rec, par)
    tr_rows[m] = pt
tr = pd.DataFrame({"record_id": rec.loc[lunar, "record_id"].values, "sample": rec.loc[lunar, "sample"].values,
                   "measured": y[lunar], **{f"{m}_transfer": v for m, v in tr_rows.items()}})
tr_mae = {m: float(np.mean(np.abs(v - y[lunar]))) for m, v in tr_rows.items()}          # four observations
lrec = rec[lunar].reset_index(drop=True)
tr_mae_comp = {}                                                                          # three compositions
for m, v in tr_rows.items():
    g_ = pd.DataFrame({"comp": lrec.base_material, "y": lrec.O2_yield_wt, "p": v}).groupby("comp").mean()
    tr_mae_comp[m] = float(np.mean(np.abs(g_.p - g_.y)))
tr.to_csv(f"{C.TABLES}/transfer_test.csv", index=False)

# ---------------------------------------------------------------- Table 3 signed errors per lunar composition
names = {"NWA 12592": "NWA 12592 (meteorite)", "60500": "Apollo 60500 (highland)", "10084": "Apollo 10084 (high-Ti mare)"}
t3 = []
for comp in ["NWA 12592", "60500", "10084"]:
    sel = (rec["base_material"] == comp).values
    row = {"lunar_composition": names[comp], "measured": y[sel].mean()}
    for m in ["M1", "M3", "M4"]:
        row[f"{m}_CV_signed_error"] = folds[m][sel].mean() - y[sel].mean()
    sel_l = (rec.loc[lunar, "base_material"] == comp).values
    for m in ["M1", "M3"]:
        row[f"{m}_transfer_signed_error"] = tr_rows[m][sel_l].mean() - y[sel].mean()
    t3.append(row)
t3 = pd.DataFrame(t3)
t3.to_csv(f"{C.TABLES}/table3_lunar_signed_errors.csv", index=False)

# ---------------------------------------------------------------- mixture departures (Section 4.1)
e0, e1 = y[rec["record_id"] == "R01"][0], y[rec["record_id"] == "R06"][0]
mix = rec[rec["base_material"] == "mixture"]
dep = pd.DataFrame({"ilmenite_fraction": mix["ilmenite_mass_fraction_added"],
                    "measured": mix["O2_yield_wt"],
                    "linear_interpolation": e0 + (e1 - e0) * mix["ilmenite_mass_fraction_added"]})
dep["departure"] = dep["measured"] - dep["linear_interpolation"]
dep.to_csv(f"{C.TABLES}/mixture_departures.csv", index=False)

# ---------------------------------------------------------------- nominal M4 fit and bootstrap (Section 4.5)
m4 = C.fit_full("M4", rec, par)
pd.DataFrame([dict(zip(["A", "B", "w_s", "w_l"], m4.t))]).to_csv(f"{C.TABLES}/m4_nominal_fit.csv", index=False)
F, T, I, N = C.descriptors(rec, par)
X4 = C.design("M4", F, T, I, N, lunar)
rng = np.random.default_rng(C.SEED)
ug = np.unique(g); lunar_groups = set(rec.loc[lunar, "composition_group"])
boot = []
for _ in range(1000):
    s = rng.choice(ug, len(ug), replace=True)
    if len(np.unique(s)) < 5:
        continue
    idx = np.concatenate([np.where(g == k)[0] for k in s])
    t = C.Saturating(2).fit(X4[idx], y[idx]).t
    boot.append({"A": t[0], "B": t[1], "w_s": t[2], "w_l": t[3], "has_lunar": bool(lunar_groups & set(s)),
                 "rank": int(np.linalg.matrix_rank(X4[idx]))})
boot = pd.DataFrame(boot)
tol = 1e-6
bs = {"retained_fits": len(boot), "fits_without_lunar": int((~boot.has_lunar).sum()),
      "rank_deficient": int((boot["rank"] < 3).sum()),
      "w_s_at_bound": int(((boot.w_s <= tol) | (boot.w_s >= 3 - tol)).sum()),
      "w_l_at_bound": int(((boot.w_l <= tol) | (boot.w_l >= 3 - tol)).sum()),
      "pct_w_l_below_w_s": float(100 * (boot.w_l < boot.w_s).mean())}
boot.to_csv(f"{C.TABLES}/bootstrap_fits.csv", index=False)
pd.DataFrame([bs]).to_csv(f"{C.TABLES}/bootstrap_summary.csv", index=False)

# ---------------------------------------------------------------- allocation grid (Section 4.5)
grid = []
for ft in (0.25, 0.5, 0.75, 1.0):
    for fl in (0.25, 0.5, 0.75, 1.0):
        mm = C.fit_full("M4", rec, par, ft, fl)
        grid.append({"f_terrestrial": ft, "f_lunar": fl, "A": mm.t[0], "B": mm.t[1], "w_s": mm.t[2], "w_l": mm.t[3]})
grid = pd.DataFrame(grid)
grid.to_csv(f"{C.TABLES}/allocation_grid.csv", index=False)

# ---------------------------------------------------------------- screening scenarios (Section 4.8)
cat = C.load_catalogue()
m3 = C.fit_full("M3", rec, par)
is_lun = (cat["class"] == "lunar").values
scr = cat[["id", "name", "class", "terrain", "FeO", "TiO2"]].copy()
scr["M3_nominal"] = C.predict_new("M3", m3, cat.FeO, cat.TiO2, 1.0, is_lun)
scr["M4_nominal"] = C.predict_new("M4", m4, cat.FeO, cat.TiO2, 1.0, is_lun)
ce5 = par.loc["Chang'E-5 soil"]
scr.to_csv(f"{C.TABLES}/screening_scenarios.csv", index=False)

out = {"table2": t2.set_index("model").round(4).to_dict("index"), "transfer_MAE": tr_mae, "transfer_MAE_composition_weighted": tr_mae_comp,
       "mixture_departures": dep["departure"].round(3).tolist(), "M4_nominal": dict(zip(["A", "B", "w_s", "w_l"], m4.t)),
       "bootstrap": bs, "w_l_range_grid": [grid.w_l.min(), grid.w_l.max()],
       "CE5_nominal": {"M3": float(C.predict_new("M3", m3, ce5.FeO_wt, ce5.TiO2_wt, 1.0, [True])[0]),
                       "M4": float(C.predict_new("M4", m4, ce5.FeO_wt, ce5.TiO2_wt, 1.0, [True])[0])},
       "NU-LHT-2M_catalogue": scr.loc[scr.name == "NU-LHT-2M", ["M3_nominal", "M4_nominal"]].iloc[0].to_dict()}
json.dump(out, open(f"{C.TABLES}/results_reduction.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- Figure 1
plt = C.style()
from matplotlib.lines import Line2D
fig, ax = plt.subplots(1, 2, figsize=(C.WIDTH["double"], 2.75))
a = ax[0]
xs = np.linspace(0, 1, 50)
a.plot(xs, e0 + (e1 - e0) * xs, color=C.COL["muted"], ls=(0, (4, 2.5)), lw=1.0,
       label="Linear interpolation of endmembers")
ser = rec[rec["origin"] == "terrestrial"].sort_values("ilmenite_mass_fraction_added")
a.errorbar(ser["ilmenite_mass_fraction_added"], ser["O2_yield_wt"], yerr=ser["O2_yield_uncertainty_wt"],
           fmt="-", marker=C.MARK["terrestrial"], color=C.COL["accent"], ms=4.5, mfc=C.COL["accent"],
           mec="white", mew=0.6, lw=1.3, elinewidth=0.8, label="Measured (NU-LHT-2M + ilmenite)", zorder=3)
for _, r in dep.iterrows():
    a.annotate(f"+{r.departure:.2f}", (r.ilmenite_fraction, r.measured), xytext=(-4, 4),
               textcoords="offset points", fontsize=C.FS["tiny"], color=C.COL["accent"], ha="right")
a.set(xlabel="Ilmenite mass fraction added", ylabel="Recovered oxygen (wt%)", xlim=(-0.03, 1.03), ylim=(0, 3.9))
C.panel_title(a, "a", "Simulant–ilmenite mixture series")
a.legend(loc="upper left")
b = ax[1]
par_rows = rec[rec["base_material"].isin(["NU-LHT-2M", "NWA 12592", "10084", "60500"])]
for _, r in par_rows.iterrows():
    Fv = par.loc[r.base_material].FeO_wt
    c = C.COL["lunar"] if r.origin == "lunar" else C.COL["terrestrial"]
    b.errorbar(Fv, r.O2_yield_wt, yerr=r.O2_yield_uncertainty_wt, fmt=C.MARK[r.origin], color=c, ms=5,
               mec="white", mew=0.6, elinewidth=0.8, zorder=3)
labels = {"NU-LHT-2M": ("NU-LHT-2M", (6, 3)), "NWA 12592": ("NWA 12592", (7, -4)),
          "10084": ("Apollo 10084", (-8, 6)), "60500": ("Apollo 60500", (6, 2))}
for k, (t, off) in labels.items():
    yy = rec.loc[rec.base_material == k, "O2_yield_wt"].mean()
    b.annotate(t, (par.loc[k].FeO_wt, yy), xytext=off, textcoords="offset points", fontsize=C.FS["tiny"],
               ha="right" if off[0] < 0 else "left", color=C.COL["ink"])
b.set(xlabel="Bulk FeO (wt%)", ylabel="Recovered oxygen (wt%)", xlim=(0, 18), ylim=(0, 1.1))
C.panel_title(b, "b", "Parent simulants and lunar materials")
b.legend(handles=[Line2D([], [], marker=C.MARK["lunar"], ls="", color=C.COL["lunar"], label="Lunar"),
                  Line2D([], [], marker=C.MARK["terrestrial"], ls="", color=C.COL["terrestrial"], label="Terrestrial simulant")],
         loc="upper left")
fig.tight_layout(w_pad=2.5); C.save(fig, "fig1_observed_yields"); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
fig, ax = plt.subplots(1, 2, figsize=(C.WIDTH["double"], 2.5), sharey=True)
lab = [C.MODEL_LABELS[m] for m in C.ORDER]
for k, (col, letter, title) in enumerate([("MAE_pooled", "a", "All ten observations"),
                                          ("MAE_lunar", "b", "Three lunar compositions")]):
    v = t2[col].values
    colors = [C.COL["accent"] if m in ("M3", "M4") else C.COL["light"] for m in C.ORDER]
    ax[k].barh(range(len(v)), v, color=colors, height=0.66, edgecolor="none")
    for i, val in enumerate(v):
        ax[k].text(val + 0.01, i, f"{val:.3f}", va="center", fontsize=C.FS["tiny"], color=C.COL["ink"])
    ax[k].set_xlim(0, t2[["MAE_pooled", "MAE_lunar"]].values.max() * 1.18)  # same scale in both panels; ax[k].set_xlabel("Mean absolute error (wt% O)")
    ax[k].xaxis.grid(True, color=C.COL["grid"], lw=0.6); ax[k].tick_params(axis="y", length=0)
    ax[k].spines["left"].set_visible(False)
    C.panel_title(ax[k], letter, title)
ax[0].set_yticks(range(len(lab))); ax[0].set_yticklabels(lab); ax[0].invert_yaxis()
fig.tight_layout(w_pad=2.0); C.save(fig, "fig2_model_errors"); plt.close(fig)
print("01_reduction_models: done")
