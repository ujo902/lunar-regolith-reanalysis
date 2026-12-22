"""Manuscript Figure 5: four measurement levels and the transitions between them (schematic; no data).

The figure has no in-figure title; the manuscript caption carries it.
"""
from matplotlib.patches import FancyBboxPatch
import common as C

plt = C.style()
ACC, INK, MUTED, LIGHT = C.COL["accent"], C.COL["ink"], C.COL["muted"], C.COL["light"]
FS = C.FS

levels = [
    ("1  Elemental inventory", "Bulk oxides\n(total Fe as FeO, TiO$_2$)", "XRF, ICP, EPMA",
     "Compiled:\n22 entries", C.COL["lunar"]),
    ("2  Phase and valence", "Host minerals;\nFe(II), Fe(III), Fe$^0$", "Modal XRD or imaging,\nMössbauer, XAS",
     "Inferred from Ti proxy;\nliterature check for CE-5", MUTED),
    ("3  Accessible sites", "Exposed metal, defects,\ninterfaces; encapsulation", "Chemisorption, TEM,\noperando spectroscopy",
     "Not measured\nin this dataset", LIGHT),
    ("4  Turnover", "Rate and selectivity\nper accessible site", "Standardized test at\ndifferential conversion",
     "Not measured\nin this dataset", LIGHT),
]
trans = [("1 → 2  phase allocation", "assumed here", False),
         ("2 → 3  reduction / activation", "measured here as recovered\noxygen (a process yield)", True),
         ("3 → 4  catalytic reaction", "not measured in this dataset", False)]

fig, ax = plt.subplots(figsize=(C.WIDTH["double"], 2.75))
ax.set_xlim(0, 110.5); ax.set_ylim(-10, 33); ax.axis("off")
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
W, H, gap, y0 = 24.2, 30, 4.2, 2
xs = [0.5 + i * (W + gap) for i in range(4)]
for x, (title, what, how, status, col) in zip(xs, levels):
    ax.add_patch(FancyBboxPatch((x, y0), W, H, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=col, lw=1.2))
    ax.add_patch(FancyBboxPatch((x, y0 + H - 5.6), W, 5.6, boxstyle="round,pad=0,rounding_size=1.2", fc=col, ec=col, lw=1.2))
    ax.add_patch(plt.Rectangle((x, y0 + H - 5.6), W, 2, fc=col, ec="none"))   # square off the header's lower corners
    ax.text(x + W / 2, y0 + H - 2.8, title, ha="center", va="center", color="white", fontsize=FS["base"], weight="bold")
    ax.text(x + W / 2, y0 + H - 11.2, what, ha="center", va="center", color=INK, fontsize=FS["small"], linespacing=1.25)
    ax.text(x + W / 2, y0 + 12.4, how, ha="center", va="center", color=MUTED, fontsize=FS["tiny"], style="italic",
            linespacing=1.25)
    ax.text(x + W / 2, y0 + 4.6, status, ha="center", va="center", color=INK if col != LIGHT else MUTED,
            fontsize=FS["tiny"], weight="bold", linespacing=1.2)
for i, (name, st, here) in enumerate(trans):
    xa, xb = xs[i] + W + 0.5, xs[i + 1] - 0.5
    c = ACC if here else MUTED
    ax.annotate("", xy=(xb, y0 + H / 2), xytext=(xa, y0 + H / 2),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5, mutation_scale=9, shrinkA=0, shrinkB=0))
    xm = (xa + xb) / 2
    ax.plot([xm, xm], [y0 - 0.5, y0 - 2.2], color=c, lw=0.8)
    ax.text(xm, y0 - 2.8, name, ha="center", va="top", fontsize=FS["small"], color=c, weight="bold")
    ax.text(xm, y0 - 6.3, st, ha="center", va="top", fontsize=FS["tiny"], color=c, linespacing=1.2)
C.save(fig, "fig5_hierarchy"); plt.close(fig)
print("04_hierarchy_figure: done")
