"""
Shared data loading, descriptors, models and validation for the lunar regolith reanalysis.

All scripts in this folder import this module. Nothing here writes files.
"""
import os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, nnls
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TABLES = os.path.join(ROOT, "outputs", "tables")
FIGS = os.path.join(ROOT, "outputs", "figures")
os.makedirs(TABLES, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

FEO_PER_TIO2 = 71.844 / 79.866          # mass of FeO paired with unit TiO2 in FeTiO3
SEED = 42                               # bootstrap seed
RF_SEED = 0                             # random-forest seed

# ---------------------------------------------------------------- plotting style
# Figures are drawn at their final printed size, so 7-pt text in the code is 7-pt text in the journal.
# Widths: double column 7.0 in (178 mm) fits Elsevier (190 mm max) and ACS (7 in);
#         single column 3.35 in (85 mm) fits Elsevier (90 mm) and ACS (3.25 in, use 3.25 if targeting ACS).
WIDTH = {"single": 3.35, "onehalf": 5.5, "double": 7.0}

# Colour-blind-safe pair (blue / vermilion family) plus greys; every colour is also paired with a marker
# or line style so the figures stay readable in greyscale print.
COL = {"lunar": "#1f5fa8", "terrestrial": "#7d838c", "accent": "#c4572a", "ink": "#1a1a1a",
       "muted": "#5f6670", "light": "#a9aeb6", "grid": "#e6e8eb"}
MARK = {"lunar": "o", "terrestrial": "s"}

# Output settings. Override from the shell, e.g.  FIG_FORMATS=png,pdf FIG_DPI=300 python code/run_all.py
FIG_FORMATS = os.environ.get("FIG_FORMATS", "png,pdf,svg,tiff").split(",")
FIG_DPI = int(os.environ.get("FIG_DPI", "600"))

FS = {"base": 7.5, "small": 6.8, "tiny": 6.2, "panel": 8.5}   # font sizes in points
_FONT = None


def _pick_font():
    """Arial or Helvetica if installed (journal preference); otherwise Liberation Sans, which has the
    same metrics as Arial and ships with Ubuntu; DejaVu Sans as a last resort."""
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    for name in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
        if name in have:
            return name
    return "DejaVu Sans"


def style():
    global _FONT
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _FONT = _pick_font()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [_FONT], "font.size": FS["base"],
        "mathtext.fontset": "custom", "mathtext.rm": _FONT, "mathtext.it": f"{_FONT}:italic",
        "mathtext.bf": f"{_FONT}:bold", "mathtext.sf": _FONT, "mathtext.cal": _FONT,
        "mathtext.default": "regular",
        "axes.labelsize": FS["base"], "axes.titlesize": FS["panel"], "axes.linewidth": 0.7,
        "axes.edgecolor": COL["ink"], "axes.labelcolor": COL["ink"], "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.labelsize": FS["small"], "ytick.labelsize": FS["small"], "xtick.direction": "out",
        "ytick.direction": "out", "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.color": COL["ink"], "ytick.color": COL["ink"],
        "legend.fontsize": FS["small"], "legend.frameon": False, "legend.handlelength": 1.6,
        "lines.linewidth": 1.3, "lines.markersize": 4.5, "errorbar.capsize": 2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",   # editable text in PDF/SVG
        "savefig.dpi": FIG_DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "figure.dpi": 100})
    return plt


def panel_title(ax, letter, text):
    """Bold panel letter followed by a short panel heading, left-aligned above the axes."""
    ax.set_title(f"$\\bf{{{letter}}}$   {text}", loc="left", fontsize=FS["panel"], color=COL["ink"], pad=6)


def save(fig, name):
    """Write the figure in every format listed in FIG_FORMATS.

    png  - 600 dpi raster for viewing and for submission systems that want PNG
    pdf  - vector, fonts embedded as TrueType (editable)
    svg  - vector, text kept as text, for editing in Inkscape or Illustrator
    tiff - 600 dpi, LZW compressed, RGB (Elsevier's preferred raster format)
    """
    for ext in FIG_FORMATS:
        ext = ext.strip().lower()
        path = os.path.join(FIGS, f"{name}.{ext}")
        if ext in ("tif", "tiff"):
            import io
            from PIL import Image
            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor="white")
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
            img.save(path, compression="tiff_lzw", dpi=(FIG_DPI, FIG_DPI))
        else:
            fig.savefig(path, facecolor="white")


# ---------------------------------------------------------------- data
def load_records():
    rec = pd.read_csv(os.path.join(DATA, "reduction_records.csv"))
    par = pd.read_csv(os.path.join(DATA, "parent_compositions.csv")).set_index("material")
    return rec, par


def load_catalogue():
    return pd.read_csv(os.path.join(DATA, "feedstock_catalogue.csv"))


# ---------------------------------------------------------------- descriptors
def descriptors(rec, par, f_terr=1.0, f_lun=1.0):
    """Return F (total FeO), T (TiO2), I (ilmenite-compatible FeO) and N (residual FeO) per record.

    f_terr, f_lun: fraction of matrix TiO2 assigned to ilmenite for terrestrial and lunar matrices.
    Added ilmenite in the mixtures is always assigned entirely to the ilmenite component.
    """
    nu = par.loc["NU-LHT-2M"]; il = par.loc["ilmenite"]
    F, T, I = [], [], []
    for _, r in rec.iterrows():
        x = r["ilmenite_mass_fraction_added"]
        if r["origin"] == "terrestrial":
            Fm, Tm = (1 - x) * nu.FeO_wt, (1 - x) * nu.TiO2_wt
            F.append(Fm + x * il.FeO_wt); T.append(Tm + x * il.TiO2_wt)
            I.append(min(Fm, f_terr * Tm * FEO_PER_TIO2) + x * il.FeO_wt)
        else:
            p = par.loc[r["base_material"]]
            F.append(p.FeO_wt); T.append(p.TiO2_wt)
            I.append(min(p.FeO_wt, f_lun * p.TiO2_wt * FEO_PER_TIO2))
    F, T, I = map(np.asarray, (F, T, I))
    return F, T, I, F - I


def ilm_fe(F, T, f):
    return np.minimum(F, f * T * FEO_PER_TIO2)


# ---------------------------------------------------------------- models
class NNLS:
    """Non-negative linear least squares through the origin."""
    def fit(self, X, y):
        self.c, _ = nnls(X, y); return self

    def predict(self, X):
        return X @ self.c


class Saturating:
    """y = A R / (B + R), with R = X[:,0] + sum_k w_k X[:,k]. Bounds: A 0.1-20, B 0.1-500, w 0-3."""
    def __init__(self, n_w):
        self.n_w = n_w

    def _f(self, t, X):
        R = X[:, 0] + (X[:, 1:] @ t[2:] if self.n_w else 0.0)
        return t[0] * R / (t[1] + R)

    def fit(self, X, y):
        x0 = np.r_[4.0, 10.0, [0.5] * self.n_w]
        lb = np.r_[0.1, 0.1, [0.0] * self.n_w]; ub = np.r_[20.0, 500.0, [3.0] * self.n_w]
        self.t = least_squares(lambda t: self._f(t, X) - y, x0, bounds=(lb, ub)).x
        return self

    def predict(self, X):
        return self._f(self.t, X)


def design(name, F, T, I, N, lunar):
    """Feature matrix for model `name`."""
    return {
        "M1": F[:, None], "M2": F[:, None], "M7": F[:, None],
        "M3": np.c_[I, N], "M6": np.c_[I, N],
        "M4": np.c_[I, np.where(~lunar, N, 0.0), np.where(lunar, N, 0.0)],
        "M5": np.c_[F, T],
    }[name]


def make(name):
    return {
        "M1": lambda: NNLS(), "M2": lambda: Saturating(0), "M3": lambda: Saturating(1),
        "M4": lambda: Saturating(2), "M6": lambda: NNLS(), "M7": lambda: LinearRegression(),
        "M5": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=RF_SEED),
    }[name]


MODEL_LABELS = {"M1": "M1 bulk linear", "M2": "M2 bulk saturating", "M3": "M3 phase proxy",
                "M4": "M4 origin proxy", "M5": "M5 random forest", "M6": "M6 phase linear",
                "M7": "M7 bulk plus intercept"}
# fitted parameters for the parametric models; the random forest is described by its number of trees instead
N_PARAMS = {"M1": 1, "M2": 2, "M3": 3, "M4": 4, "M5": None, "M6": 2, "M7": 2}
N_TREES = {"M1": None, "M2": None, "M3": None, "M4": None, "M5": 300, "M6": None, "M7": None}
ORDER = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]


# ---------------------------------------------------------------- validation
def loco_predictions(name, rec, par, f_terr=1.0, f_lun=1.0):
    """Leave-one-composition-out predictions (9 groups; both meteorite records withheld together)."""
    F, T, I, N = descriptors(rec, par, f_terr, f_lun)
    lunar = (rec["origin"] == "lunar").values
    X = design(name, F, T, I, N, lunar); y = rec["O2_yield_wt"].values; g = rec["composition_group"].values
    p = np.zeros(len(y))
    for grp in np.unique(g):
        te = g == grp
        p[te] = make(name)().fit(X[~te], y[~te]).predict(X[te])
    return p


def lunar_by_composition(rec, pred):
    """Average predictions and responses within each lunar composition (equal weight per composition)."""
    df = pd.DataFrame({"comp": rec["base_material"], "y": rec["O2_yield_wt"], "p": pred})[rec["origin"] == "lunar"]
    return df.groupby("comp", sort=False).mean()


def metrics(rec, pred):
    y = rec["O2_yield_wt"].values
    lb = lunar_by_composition(rec, pred)
    return {"R2_pooled": r2_score(y, pred), "MAE_pooled": float(np.mean(np.abs(pred - y))),
            "MAE_lunar": float(np.mean(np.abs(lb.p - lb.y))),
            "MAPE_lunar_pct": float(100 * np.mean(np.abs(lb.p - lb.y) / lb.y))}


def transfer_predictions(name, rec, par):
    """Train on the six terrestrial (simulant-ilmenite) records; predict the four lunar records."""
    F, T, I, N = descriptors(rec, par)
    lunar = (rec["origin"] == "lunar").values
    X = design(name, F, T, I, N, lunar); y = rec["O2_yield_wt"].values
    m = make(name)().fit(X[~lunar], y[~lunar])
    return m.predict(X[lunar])


def fit_full(name, rec, par, f_terr=1.0, f_lun=1.0):
    F, T, I, N = descriptors(rec, par, f_terr, f_lun)
    lunar = (rec["origin"] == "lunar").values
    return make(name)().fit(design(name, F, T, I, N, lunar), rec["O2_yield_wt"].values)


def predict_new(name, model, F, T, f, lunar_matrix):
    """Predict yield for new compositions (arrays F, T) with allocation f and matrix origin flags."""
    F = np.atleast_1d(np.asarray(F, float)); T = np.atleast_1d(np.asarray(T, float))
    lunar_matrix = np.atleast_1d(lunar_matrix)
    I = ilm_fe(F, T, f); N = F - I
    return model.predict(design(name, F, T, I, N, lunar_matrix))


# ---------------------------------------------------------------- compositional analysis
OX7 = ["SiO2", "TiO2", "Al2O3", "FeO", "MgO", "CaO", "Na2O"]


def clr(cat, oxides, zero=0.05):
    c = cat[oxides].astype(float).copy()
    c[c <= 0] = zero
    c = c.div(c.sum(axis=1), axis=0)
    L = np.log(c)
    return L.sub(L.mean(axis=1), axis=0)
