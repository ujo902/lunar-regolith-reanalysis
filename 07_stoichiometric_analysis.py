
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as C

# =====================================================
# 1. Load existing experimental data and descriptors
# =====================================================

rec, par = C.load_records()

F, T, I, N = C.descriptors(rec, par)

M_O = 15.999
M_FeO = 71.844

# =====================================================
# 2. Stoichiometric oxygen calculations
# =====================================================

df = rec.copy()

df["FeO_wt"] = F
df["TiO2_wt"] = T
df["Ilmenite_FeO_equivalent_wt"] = I
df["Residual_FeO_equivalent_wt"] = N

df["O_Fe_max_wt"] = F * M_O / M_FeO
df["O_ilmenite_max_wt"] = I * M_O / M_FeO

df["Apparent_Fe_recovery_pct"] = (
    df["O2_yield_wt"] / df["O_Fe_max_wt"]
) * 100

df["Ilmenite_sufficiency_ratio"] = (
    df["O2_yield_wt"] /
    df["O_ilmenite_max_wt"].replace(0, np.nan)
)

df["O_excess_over_ilmenite_wt"] = np.maximum(
    df["O2_yield_wt"] - df["O_ilmenite_max_wt"],
    0
)

# =====================================================
# 3. Export complete results
# =====================================================

columns = [
    "record_id",
    "sample",
    "FeO_wt",
    "TiO2_wt",
    "Ilmenite_FeO_equivalent_wt",
    "O2_yield_wt",
    "O2_yield_uncertainty_wt",
    "O_Fe_max_wt",
    "O_ilmenite_max_wt",
    "Apparent_Fe_recovery_pct",
    "Ilmenite_sufficiency_ratio",
    "O_excess_over_ilmenite_wt"
]

result = df[columns]

result.to_csv(
    f"{C.TABLES}/stoichiometric_oxygen_analysis.csv",
    index=False
)

# =====================================================
# 4. Parent-material comparison
# =====================================================

parents = df[df["base_material"] != "mixture"].copy()

summary = parents.groupby(
    "base_material", sort=False
).mean(numeric_only=True).reset_index()

summary.to_csv(
    f"{C.TABLES}/stoichiometric_parent_summary.csv",
    index=False
)

# =====================================================
# 5. Generate scientific figure
# =====================================================

plt = C.style()

fig, ax = plt.subplots(
    1, 2, figsize=(7.0, 3.2)
)

labels = [
    x.replace("NWA 12592", "NWA 12592")
    .replace("10084", "Apollo 10084")
    .replace("60500", "Apollo 60500")
    for x in summary["base_material"]
]

x = np.arange(len(summary))
width = 0.25

# Panel A: Oxygen inventory

ax[0].bar(
    x - width,
    summary["O_Fe_max_wt"],
    width,
    label="All-Fe(II) inventory",
    color="#A9AEB6"
)

ax[0].bar(
    x,
    summary["O_ilmenite_max_wt"],
    width,
    label="Ilmenite-only ceiling",
    color="#1F5FA8"
)

ax[0].bar(
    x + width,
    summary["O2_yield_wt"],
    width,
    label="Measured oxygen",
    color="#C4572A"
)

ax[0].set_ylabel("Oxygen (wt%)")
ax[0].set_xticks(x)
ax[0].set_xticklabels(
    labels, rotation=35, ha="right"
)

ax[0].legend(fontsize=6.5)
ax[0].set_title("(a) Oxygen inventory")

# Panel B: Ilmenite sufficiency

ratios = summary["Ilmenite_sufficiency_ratio"]

colors = [
    "#C4572A" if r > 1 else "#1F5FA8"
    for r in ratios
]

bars = ax[1].bar(x, ratios, color=colors)

ax[1].axhline(
    1, color="black",
    linestyle="--", linewidth=1
)

for bar, value in zip(bars, ratios):
    ax[1].text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.06,
        f"{value:.2f}",
        ha="center",
        fontsize=7
    )

ax[1].set_ylim(0, max(1.2, ratios.max() * 1.18))
ax[1].set_xticks(x)
ax[1].set_xticklabels(
    labels, rotation=35, ha="right"
)
ax[1].set_ylabel("Ilmenite sufficiency ratio")
ax[1].set_title("(b) Ilmenite sufficiency")

fig.tight_layout()

C.save(fig, "fig6_stoichiometric_analysis")

plt.close(fig)

# =====================================================
# 6. Display numerical results
# =====================================================

print("\nSTOICHIOMETRIC OXYGEN ANALYSIS\n")

print(summary[[
    "base_material",
    "O2_yield_wt",
    "O_Fe_max_wt",
    "O_ilmenite_max_wt",
    "Apparent_Fe_recovery_pct",
    "Ilmenite_sufficiency_ratio",
    "O_excess_over_ilmenite_wt"
]].round(4).to_string(index=False))

print("\nAnalysis completed successfully.")
print("Tables saved in outputs/tables/")
print("Figures saved in outputs/figures/")
