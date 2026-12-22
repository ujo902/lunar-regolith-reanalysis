"""
Chang'E-5 titanium-allocation analyses: manuscript Section 2.5, Section 4.8, Table 4 and Figure 4.

The ilmenite abundances are the Rietveld results of Li et al. (2022), reported in wt% in their
Supplementary Table 5 (4.3-4.6 wt%, mean 4.5 wt%, three aliquots). The fraction f of bulk TiO2 held in
ilmenite is f = w(ilm) x 52.65 / TiO2(bulk).

Analysis A: Chang'E-5-only update - models fitted at the nominal allocation (f = 1) are kept; only the
            Chang'E-5 descriptors change with f.
Analysis B: shared allocation - the same f is applied to the three lunar training compositions and to
            Chang'E-5, and the models are refitted. The terrestrial allocation stays at 1.
Neither analysis validates a prediction.

Outputs (outputs/tables): allocation_fractions.csv, table4_ce5_allocation.csv
Outputs (outputs/figures): fig4_ce5_allocation.(png|pdf|svg|tiff)
"""
import numpy as np
import pandas as pd
import common as C

rec, par = C.load_records()
ce5 = par.loc["Chang'E-5 soil"]
TIO2_ILM = 52.65                        # wt% TiO2 in stoichiometric FeTiO3

# ---------------------------------------------------------------- allocation fractions (mass basis, measured)
ab = pd.read_csv(f"{C.DATA}/ce5_ilmenite_abundance.csv")
ab["f"] = ab.ilmenite_wt_pct / 100 * TIO2_ILM / ce5.TiO2_wt
ab.to_csv(f"{C.TABLES}/allocation_fractions.csv", index=False)
f_lo, f_hi = ab.f.iloc[:3].min(), ab.f.iloc[:3].max()
f_mean = float(ab.loc[ab["sample"] == "mean of three", "f"].iloc[0])


def ce5_pred(m3, m4, f):
    return (float(C.predict_new("M3", m3, ce5.FeO_wt, ce5.TiO2_wt, f, [True])[0]),
            float(C.predict_new("M4", m4, ce5.FeO_wt, ce5.TiO2_wt, f, [True])[0]))


m3n, m4n = C.fit_full("M3", rec, par), C.fit_full("M4", rec, par)


def both(f):
    a3, a4 = ce5_pred(m3n, m4n, f)
    m3b, m4b = C.fit_full("M3", rec, par, 1.0, f), C.fit_full("M4", rec, par, 1.0, f)
    b3, b4 = ce5_pred(m3b, m4b, f)
    return a3, a4, b3, b4, m3b.t[2], m4b.t[3]


cases = [("Nominal upper bound", 1.0),
         ("4.6 wt% (highest aliquot)", f_hi),
         ("4.5 wt% (mean of three)", f_mean),
         ("4.3 wt% (lowest aliquot)", f_lo)]
t4 = []
for label, f in cases:
    a3, a4, b3, b4, w3, wl = both(f)
    t4.append({"case": label, "f_lunar": f, "A_M3_fixed_fits": a3, "A_M4_fixed_fits": a4,
               "B_M3_refitted": b3, "B_M4_refitted": b4, "B_w_M3": w3, "B_w_l_M4": wl})
t4 = pd.DataFrame(t4)
t4.to_csv(f"{C.TABLES}/table4_ce5_allocation.csv", index=False)

# ---------------------------------------------------------------- Figure 4
f = np.linspace(0.40, 1.0, 61)
curves = np.array([both(x) for x in f])
A3, A4, B3, B4, W3, WL = curves.T
plt = C.style()
ACC, GREY = C.COL["accent"], C.COL["muted"]
fig, ax = plt.subplots(1, 2, figsize=(C.WIDTH["double"], 2.85), gridspec_kw=dict(width_ratios=[1.3, 1]))
for a in ax:
    a.axvspan(f_lo, f_hi, color="#f3e3db", zorder=0, lw=0)
    a.axvline(f_mean, color="#c99a85", lw=0.8, zorder=0.5)
    a.set_xlim(0.40, 1.02); a.set_xlabel("Fraction of lunar TiO$_2$ assigned to ilmenite, $\\it{f}$")
a = ax[0]
a.plot(f, B3, color=ACC, lw=1.5, label="B, M3"); a.plot(f, B4, color=GREY, lw=1.5, label="B, M4")
a.plot(f, A3, color=ACC, lw=1.5, ls=(0, (4, 2)), label="A, M3"); a.plot(f, A4, color=GREY, lw=1.5, ls=(0, (4, 2)), label="A, M4")
a.scatter([1, 1], [A3[-1], A4[-1]], color=[ACC, GREY], zorder=5, s=14)
a.text(0.99, A4[-1] - 0.045, "nominal\n($f$ = 1)", ha="right", va="top", fontsize=C.FS["tiny"], linespacing=1.15)
a.text(0.80, 0.93, "B: shared allocation, refitted", fontsize=C.FS["tiny"])
a.text(0.79, 0.45, "A: Chang'E-5-only update,\nfits fixed", fontsize=C.FS["tiny"], linespacing=1.2)
a.text(f_hi + 0.012, 0.72, "measured\nilmenite\n4.3–4.6 wt%", ha="left", va="center", fontsize=C.FS["tiny"], color="#8a4a30",
       linespacing=1.1)
a.set_ylabel("Chang'E-5 predicted yield (wt% O)"); a.set_ylim(0.25, 1.0)
C.panel_title(a, "a", "Scenario predictions")
a.legend(loc="lower right", ncol=2, columnspacing=1.0)
b = ax[1]
b.plot(f, W3, color=ACC, lw=1.5, label="B, M3 shared weight $w$")
b.plot(f, WL, color=GREY, lw=1.5, label="B, M4 lunar weight $w_l$")
b.axhline(m3n.t[2], color=ACC, lw=1.2, ls=(0, (4, 2)), label="A, M3 (fixed)")
b.axhline(m4n.t[3], color=GREY, lw=1.2, ls=(0, (4, 2)), label="A, M4 (fixed)")
b.set_ylabel("Fitted residual-Fe weight"); b.set_ylim(0, 0.2)
C.panel_title(b, "b", "Refitted weights compensate")
b.legend(loc="upper right")
fig.tight_layout(w_pad=1.8); C.save(fig, "fig4_ce5_allocation"); plt.close(fig)
print("03_ce5_allocation: done")
