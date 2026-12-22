"""
Compare regenerated results with the values reported in the manuscript (v8).

Prints one line per value: PASS when the regenerated number rounds to the manuscript value within the
stated tolerance, CHECK otherwise. Run after scripts 01-04 and 06.
"""
import json
import pandas as pd
import common as C

T = C.TABLES
t2 = pd.read_csv(f"{T}/table2_model_performance.csv").set_index("model")
t3 = pd.read_csv(f"{T}/table3_lunar_signed_errors.csv").set_index("lunar_composition")
t4 = pd.read_csv(f"{T}/table4_ce5_allocation.csv").set_index("case")
rr = json.load(open(f"{T}/results_reduction.json"))
rc = json.load(open(f"{T}/results_composition.json"))

checks = []  # (label, regenerated, manuscript, tolerance)
ms_t2 = {  # model: (R2, pooled MAE, lunar MAE, lunar MAPE %)
    "M1 bulk linear": (0.894, 0.336, 0.305, 177.2), "M2 bulk saturating": (0.896, 0.335, 0.450, 242.7),
    "M3 phase proxy": (0.956, 0.190, 0.147, 34.7), "M4 origin proxy": (0.964, 0.185, 0.130, 44.9),
    "M5 random forest": (0.714, 0.524, 0.435, 307.5), "M6 phase linear": (0.872, 0.362, 0.247, 138.3),
    "M7 bulk plus intercept": (0.867, 0.385, 0.362, 237.0)}
for m, (r2, mae, lmae, mape) in ms_t2.items():
    rf = m.startswith("M5")
    checks += [(f"Table 2 {m} R2", t2.loc[m, "R2_pooled"], r2, 0.01 if rf else 0.0005),
               (f"Table 2 {m} pooled MAE", t2.loc[m, "MAE_pooled"], mae, 0.01 if rf else 0.0005),
               (f"Table 2 {m} lunar MAE", t2.loc[m, "MAE_lunar"], lmae, 0.01 if rf else 0.0005),
               (f"Table 2 {m} lunar MAPE %", t2.loc[m, "MAPE_lunar_pct"], mape, 2.0 if rf else 0.05)]
ms_t3 = {"NWA 12592 (meteorite)": (0.250, -0.028, -0.046, 0.257, 0.191),
         "Apollo 60500 (highland)": (0.284, -0.051, -0.081, 0.294, 0.231),
         "Apollo 10084 (high-Ti mare)": (0.382, 0.361, 0.262, 0.396, 0.519)}
cols = ["M1_CV_signed_error", "M3_CV_signed_error", "M4_CV_signed_error", "M1_transfer_signed_error", "M3_transfer_signed_error"]
for comp, vals in ms_t3.items():
    for c, v in zip(cols, vals):
        checks.append((f"Table 3 {comp} {c}", t3.loc[comp, c], v, 0.0005))
for m, v in {"M1": 0.301, "M3": 0.283, "M2": 0.596, "M6": 0.901}.items():
    checks.append((f"Transfer lunar-observation MAE {m}", rr["transfer_MAE"][m], v, 0.0005))
for m, v in {"M1": 0.316, "M3": 0.313, "M2": 0.635, "M6": 0.974}.items():
    checks.append((f"Transfer composition-weighted MAE {m}", rr["transfer_MAE_composition_weighted"][m], v, 0.0005))
for i, v in enumerate([0.287, 0.803, 0.605, 0.048]):
    checks.append((f"Mixture departure {i + 1}", rr["mixture_departures"][i], v, 0.001))  # exact value 0.8025 for #2
m4 = rr["M4_nominal"]
checks += [("M4 nominal A", m4["A"], 5.616, 0.002), ("M4 nominal B", m4["B"], 29.90, 0.02),
           ("M4 nominal w_s", m4["w_s"], 0.453, 0.0005), ("M4 nominal w_l", m4["w_l"], 0.0055, 0.0001)]
bs = rr["bootstrap"]
checks += [("Bootstrap retained fits", bs["retained_fits"], 926, 0), ("Bootstrap fits without lunar", bs["fits_without_lunar"], 23, 0),
           ("Bootstrap w_s at bound", bs["w_s_at_bound"], 116, 0), ("Bootstrap w_l at bound", bs["w_l_at_bound"], 264, 0),
           ("Bootstrap % w_l < w_s", bs["pct_w_l_below_w_s"], 92.2, 0.06),
           ("Allocation grid w_l min", rr["w_l_range_grid"][0], 0.0055, 0.0001), ("Allocation grid w_l max", rr["w_l_range_grid"][1], 0.205, 0.0005),
           ("CE-5 nominal M3", rr["CE5_nominal"]["M3"], 0.886, 0.0005), ("CE-5 nominal M4", rr["CE5_nominal"]["M4"], 0.748, 0.0005),
           ("NU-LHT-2M catalogue M3", rr["NU-LHT-2M_catalogue"]["M3_nominal"], 0.097, 0.0005),
           ("NU-LHT-2M catalogue M4", rr["NU-LHT-2M_catalogue"]["M4_nominal"], 0.331, 0.0005)]
ms_t4 = {"4.6 wt% (highest aliquot)": (0.484, 0.536, 0.400, 0.898, 0.872),
         "4.5 wt% (mean of three)": (0.474, 0.529, 0.392, 0.901, 0.876),
         "4.3 wt% (lowest aliquot)": (0.453, 0.513, 0.377, 0.907, 0.884)}
for case, vals in ms_t4.items():
    for c, v in zip(["f_lunar", "A_M3_fixed_fits", "A_M4_fixed_fits", "B_M3_refitted", "B_M4_refitted"], vals):
        checks.append((f"Table 4 {case} {c}", t4.loc[case, c], v, 0.0005))
checks += [("PCA PC1 variance %", rc["PCA_variance_pct"][0], 62, 0.6), ("PCA PC2 variance %", rc["PCA_variance_pct"][1], 29, 0.6),
           ("AUC nominal", rc["AUC_nominal"], 1.00, 0.001), ("AUC without Na2O", rc["AUC_no_Na"], 0.634, 0.0005),
           ("AUC without Na2O and averages", rc["AUC_no_Na_no_avg"], 0.514, 0.0005)]
fc = rc["fidelity_counts_nominal_zero"]
checks += [("Fidelity count nominal", fc["('True', 'True')"], 3, 0), ("Fidelity count without averages", fc["('True', 'False')"], 5, 0),
           ("Fidelity count without Na2O", fc["('False', 'True')"], 9, 0), ("Fidelity count without Na2O and averages", fc["('False', 'False')"], 12, 0)]

pv = rc["provenance_sensitivity"]
ex, rp = pv["LMS-1 excluded"], pv["LMS-1 and LHS-1 from manufacturer XRF"]
checks += [("Provenance: min simulant Na2O", ex["min_simulant_Na2O"], 1.5, 0), ("Provenance: max lunar Na2O", ex["max_lunar_Na2O"], 0.48, 0),
           ("Provenance: AUC with Na2O, LMS-1 excluded", ex["AUC_with_Na2O_with_averages"], 1.00, 0.001),
           ("Provenance: AUC with Na2O, manufacturer analyses", rp["AUC_with_Na2O_with_averages"], 1.00, 0.001),
           ("Provenance: AUC without Na2O, LMS-1 excluded", ex["AUC_without_Na2O_with_averages"], 0.587, 0.0005),
           ("Provenance: AUC without Na2O, manufacturer analyses", rp["AUC_without_Na2O_with_averages"], 0.554, 0.0005),
           ("Provenance: AUC without Na2O or averages, LMS-1 excluded", ex["AUC_without_Na2O_without_averages"], 0.462, 0.0005),
           ("Provenance: AUC without Na2O or averages, manufacturer", rp["AUC_without_Na2O_without_averages"], 0.371, 0.0005)]
g = rc["LMS1_analysis_gap"]
checks += [("LMS-1 compiled vs manufacturer Aitchison distance", g["aitchison_distance_compiled_vs_manufacturer"], 2.44, 0.006),
           ("Share of simulant pairs closer than the two LMS-1 analyses (%)", 100 * g["fraction_of_simulant_pairs_closer"], 66, 0.6)]
ri = json.load(open(f"{T}/results_independent_protocol.json"))
t5 = ri["table5"]; r10 = ri["10084"]; ar = ri["allen_regression_all16"]
for key, (mae, q2) in {"total oxygen yield | Bulk Fe": (0.224, 0.82), "total oxygen yield | Measured ilmenite Fe + other Fe": (0.258, 0.75),
                       "total oxygen yield | Measured ilmenite Fe only": (0.496, 0.20), "oxygen yield from FeO | Bulk Fe": (0.097, 0.93),
                       "oxygen yield from FeO | Measured ilmenite Fe + other Fe": (0.085, 0.94),
                       "oxygen yield from FeO | Measured ilmenite Fe only": (0.272, 0.53)}.items():
    checks += [(f"Table 5 {key} MAE", t5[key]["MAE"], mae, 0.0005), (f"Table 5 {key} Q2", t5[key]["Q2"], q2, 0.005)]
checks += [("Allen regression slope (published 0.19)", ar["slope"], 0.19, 0.005), ("Allen regression intercept (published 0.55)", ar["intercept"], 0.55, 0.005),
           ("Allen regression r2 (published 0.87)", ar["r2"], 0.87, 0.005), ("10084 flowing/static yield ratio", r10["ratio"], 3.1, 0.05),
           ("10084 proxy ilmenite share of Fe (%)", 100 * r10["proxy_ilmenite_share_of_Fe"], 44, 0.5),
           ("10084 implied f (total Fe)", r10["implied_f_total_Fe"], 0.52, 0.005), ("10084 implied f (ferrous Fe)", r10["implied_f_ferrous_Fe"], 0.56, 0.005)]
bsn = ri["basis_sensitivity"]
checks += [("Max MAE change, all-iron vs ferrous basis", max(abs(bsn[k]["MAE"] - t5[k]["MAE"]) for k in bsn), 0.004, 0.0005)]

n_pass = 0
for label, got, ms, tol in checks:
    ok = abs(float(got) - float(ms)) <= tol + 1e-9
    n_pass += ok
    print(f"{'PASS ' if ok else 'CHECK'}  {label:<62} regenerated {float(got):>10.4f}   manuscript {ms}")
print(f"\n{n_pass}/{len(checks)} values match the manuscript within tolerance.")
print("Random-forest (M5) values can differ slightly between scikit-learn versions; a looser tolerance is used for them.")
