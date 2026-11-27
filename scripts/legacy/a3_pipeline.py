# %% [code] setup
# ---------------------------------------------------------------------------
# Assignment 3 - Feature engineering on the Ames housing data (Kaggle:
# "House Prices - Advanced Regression Techniques").  Every number quoted in
# the written report is produced by the code in this notebook and stored in
# the dictionary R (written to results.json at the end).
# ---------------------------------------------------------------------------
import os, sys, json, hashlib, warnings, time, subprocess, textwrap
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats

import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (OneHotEncoder, StandardScaler, MinMaxScaler,
                                   RobustScaler, TargetEncoder, FunctionTransformer)
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.decomposition import PCA
from sklearn.feature_selection import (SelectKBest, f_regression,
                                       mutual_info_regression, SelectFromModel)
from sklearn.linear_model import RidgeCV, LassoCV, LogisticRegressionCV
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.model_selection import (train_test_split, RepeatedKFold,
                                     RepeatedStratifiedKFold, StratifiedKFold)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, balanced_accuracy_score, roc_auc_score,
                             average_precision_score, brier_score_loss,
                             log_loss, precision_recall_curve)
import imblearn
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
try:
    display
except NameError:          # running as a plain script (not in IPython)
    display = print
pd.set_option("display.width", 140, "display.max_columns", 40,
              "display.float_format", lambda v: f"{v:,.4f}")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

SEED = 7255                      # course number, used for every random split
FAST = os.environ.get("A3_FAST") == "1"   # reduced settings for debugging only
N_REPEATS = 1 if FAST else 2     # repeats of 5-fold cross-validation
DATA = os.environ.get("A3_DATA", "train.csv")
FIG = "fig"; os.makedirs(FIG, exist_ok=True)
R = {}                           # every reported number is stored here
print("python", sys.version.split()[0], "| sklearn", sklearn.__version__,
      "| pandas", pd.__version__, "| numpy", np.__version__,
      "| imbalanced-learn", imblearn.__version__)

# %% [code] load
# ---- Data provenance -------------------------------------------------------
# train.csv is the Kaggle training file (1,460 houses x 81 columns).  The
# SHA-256 digest is recorded so that the grader can confirm the exact file.
# Note the parsing pitfall: pandas treats the literal string "None" as a
# missing value by default, which would silently convert the legitimate
# MasVnrType level "None" (no masonry veneer) into NaN.  Only "NA" and the
# empty string are therefore treated as missing.
sha = hashlib.sha256(open(DATA, "rb").read()).hexdigest()
raw = pd.read_csv(DATA, keep_default_na=False, na_values=["NA", ""])
R["sha256"] = sha
R["n_rows"], R["n_cols"] = raw.shape
print("SHA-256:", sha)
print("shape:", raw.shape)
raw_default = pd.read_csv(DATA)  # default parsing, for the comparison only
R["masvnr_na_default"] = int(raw_default["MasVnrType"].isna().sum())
R["masvnr_na_correct"] = int(raw["MasVnrType"].isna().sum())
R["masvnr_none_level"] = int((raw["MasVnrType"] == "None").sum())
print(f"MasVnrType missing with default parsing: {R['masvnr_na_default']}; "
      f"with explicit NA list: {R['masvnr_na_correct']} "
      f"(the 'None' level has {R['masvnr_none_level']} houses)")
del raw_default

# %% [code] flowchart
# ---- Workflow flowchart (Graphviz) -----------------------------------------
dot_src = r'''
digraph G {
  rankdir=TB; graph [nodesep=0.2, ranksep=0.22, size="6.3,8.6", ratio=compress]; node [shape=box, style="rounded,filled", fillcolor="#F3F6FA", fontname="Helvetica", fontsize=9, margin="0.08,0.03"]; edge [fontname="Helvetica", fontsize=8, arrowsize=0.7];
  data [label="Kaggle train.csv\n1,460 houses x 79 predictors\n(SHA-256 verified; NA-only parsing)"];
  eda  [label="Part 1a  Exploratory analysis\ntypes, missingness, skew, anomalies"];
  rq   [label="Part 1b  Research questions\nRQ1 price regression (RMSLE)\nRQ2 premium-home classification (F1, AUPRC)"];
  split[label="Stratified split (seed 7255)\n80% development (n=1,168) | 20% hold-out (n=292)", fillcolor="#FFF4E0"];
  cv   [label="Repeated 5-fold cross-validation on the development set\n(same folds for every configuration)", fillcolor="#FFF4E0"];
  fe   [label="Feature engineering fitted INSIDE each training fold\nS1 imputation -> S2 encoding -> S3 creation -> S4 skew/scaling\n-> S5 training-fold outlier removal -> selection or PCA -> (SMOTE for RQ2)", fillcolor="#E8F5E9"];
  model[label="Learners\nridge (alpha by inner LOO), gradient boosting\nlogistic regression (C by inner 3-fold), random forest"];
  score[label="Test-fold metrics\nRMSLE, R2, MAE in USD | accuracy, precision, recall, F1, AUROC, AUPRC, Brier"];
  cmp  [label="Paired comparison of configurations\n(Nadeau-Bengio corrected SE)"];
  hold [label="Part 3  Refit on development set,\nscore ONCE on the hold-out set", fillcolor="#FFF4E0"];
  lit  [label="Part 5  Compare with Truong et al. (2020)\nand Sharma et al. (2024)"];
  leak [label="Leakage demonstrations\nSMOTE / target encoding / selection\nperformed before the split", fillcolor="#FDECEA"];
  data -> eda -> rq -> split -> cv -> fe -> model -> score -> cmp -> hold -> lit;
  cv -> leak [style=dashed, label="contrast"]; leak -> cmp [style=dashed];
}
'''
open(f"{FIG}/flowchart.dot", "w").write(dot_src)
try:
    subprocess.run(["dot", "-Tpng", f"{FIG}/flowchart.dot", "-o", f"{FIG}/flowchart.png"], check=True)
    from IPython.display import Image, display as _display
    _display(Image(f"{FIG}/flowchart.png", width=560))
except Exception as e:
    print("Graphviz not available:", e, "\nThe DOT source is saved in fig/flowchart.dot")

# %% [code] eda_types
# ---- Part 1a: variable types and missingness --------------------------------
df = raw.drop(columns=["Id"]).copy()
y_price = df.pop("SalePrice")
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols]
R["n_features"] = df.shape[1]
R["n_numeric_raw"] = len(num_cols)
R["n_categorical_raw"] = len(cat_cols)
# Columns whose NA means "feature absent" according to the data dictionary
STRUCTURAL_NA = ["Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
                 "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
                 "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature"]
na = df.isna().sum()
na = na[na > 0].sort_values(ascending=False)
na_tab = pd.DataFrame({"missing": na, "share": (na / len(df)).round(4),
                       "dtype": df[na.index].dtypes.astype(str),
                       "meaning": ["feature absent (structural)" if c in STRUCTURAL_NA
                                   else ("garage absent (structural)" if c == "GarageYrBlt"
                                   else "genuinely unknown") for c in na.index]})
R["n_cols_with_na"] = int(len(na))
R["n_structural_na_cols"] = int(sum(c in STRUCTURAL_NA or c == "GarageYrBlt" for c in na.index))
R["n_genuine_na_cols"] = R["n_cols_with_na"] - R["n_structural_na_cols"]
R["na_lotfrontage"] = int(na.get("LotFrontage", 0))
R["na_poolqc"] = int(na.get("PoolQC", 0))
R["na_total_cells"] = int(df.isna().sum().sum())
R["na_cell_share"] = round(float(df.isna().mean().mean()), 4)
# low-information categorical columns (one level covers > 95 % of houses)
dom = {c: df[c].value_counts(normalize=True, dropna=False).iloc[0] for c in cat_cols}
R["n_dominant_cats"] = int(sum(v > 0.95 for v in dom.values()))
R["dominant_cats"] = sorted([c for c, v in dom.items() if v > 0.95])
R["neighborhood_levels"] = int(df["Neighborhood"].nunique())
R["max_levels_col"] = max(cat_cols, key=lambda c: df[c].nunique())
R["max_levels"] = int(df[R["max_levels_col"]].nunique())
R["n_cat_levels_total"] = int(sum(df[c].nunique() for c in cat_cols))
print(f"{R['n_features']} predictors: {R['n_numeric_raw']} numeric, {R['n_categorical_raw']} categorical "
      f"({R['n_cat_levels_total']} levels in total)")
print(f"{R['n_cols_with_na']} columns contain missing values; "
      f"{R['n_structural_na_cols']} of them are structural (NA = 'none')")
display(na_tab)

# %% [code] eda_target
# ---- Part 1a: target distribution ---------------------------------------
R["price_mean"] = round(float(y_price.mean()), 2)
R["price_median"] = float(y_price.median())
R["price_min"], R["price_max"] = float(y_price.min()), float(y_price.max())
R["price_skew"] = round(float(stats.skew(y_price)), 3)
R["logprice_skew"] = round(float(stats.skew(np.log1p(y_price))), 3)
R["price_q90"] = float(y_price.quantile(0.9))
sw_raw = stats.shapiro(y_price); sw_log = stats.shapiro(np.log1p(y_price))
R["shapiro_raw_W"], R["shapiro_log_W"] = round(float(sw_raw[0]), 3), round(float(sw_log[0]), 3)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].hist(y_price / 1000, bins=50, color="#4C72B0"); ax[0].set_title("SalePrice (thousand USD)")
ax[0].set_ylabel("houses")
ax[1].hist(np.log1p(y_price), bins=50, color="#55A868"); ax[1].set_title("log(1 + SalePrice)")
stats.probplot(np.log1p(y_price), plot=ax[2]); ax[2].set_title("Normal Q-Q of log price")
ax[2].get_lines()[0].set(markersize=2.5, alpha=0.6)
plt.tight_layout(); plt.savefig(f"{FIG}/fig_target.png"); plt.show()
print(f"skewness: raw {R['price_skew']}, log {R['logprice_skew']}; "
      f"Shapiro-Wilk W: raw {R['shapiro_raw_W']}, log {R['shapiro_log_W']}")

# %% [code] eda_features
# ---- Part 1a: feature distributions, correlations, anomalies -----------------
skew_tab = df[num_cols].skew().sort_values(ascending=False)
R["n_skewed_numeric"] = int((skew_tab.abs() > 0.75).sum())
R["most_skewed"] = skew_tab.index[0]; R["most_skewed_val"] = round(float(skew_tab.iloc[0]), 1)
corr = df[num_cols].corrwith(np.log1p(y_price)).sort_values(ascending=False)
R["top_corr"] = [(c, round(float(v), 3)) for c, v in corr.head(8).items()]
R["corr_overallqual"] = round(float(corr["OverallQual"]), 3)
R["corr_grlivarea"] = round(float(corr["GrLivArea"]), 3)
# pairwise collinearity among predictors
cm = df[num_cols].corr().abs()
pairs = (cm.where(np.triu(np.ones(cm.shape), 1).astype(bool)).stack()
         .sort_values(ascending=False))
R["top_collinear"] = [(a, b, round(float(v), 3)) for (a, b), v in pairs.head(5).items()]
# distributions of eight key predictors (small multiples)
fig, axes = plt.subplots(2, 4, figsize=(11.5, 5))
for ax_, c in zip(axes.ravel(), ["GrLivArea", "LotArea", "TotalBsmtSF", "GarageArea", "OverallQual", "YearBuilt", "TotRmsAbvGrd", "MoSold"]):
    v = df[c]
    if c == "LotArea":
        ax_.hist(np.log10(v), bins=40, color="#4C72B0"); ax_.set_title("log10(LotArea)")
    elif c in ("OverallQual", "TotRmsAbvGrd", "MoSold"):
        vc = v.value_counts().sort_index(); ax_.bar(vc.index.astype(str), vc.values, color="#55A868"); ax_.set_title(c)
        if c == "MoSold": ax_.tick_params(axis="x", labelsize=7)
    else:
        ax_.hist(v, bins=40, color="#4C72B0"); ax_.set_title(c)
    ax_.set_ylabel("houses" if c in ("GrLivArea", "OverallQual") else "")
plt.suptitle("Distributions of eight predictors (areas in sq ft; OverallQual 1-10; MoSold 1-12)", y=1.0)
plt.tight_layout(); plt.savefig(f"{FIG}/fig_predictors.png"); plt.show()
R["lotarea_max"] = int(df["LotArea"].max()); R["lotarea_median"] = float(df["LotArea"].median())
R["yearbuilt_min"] = int(df["YearBuilt"].min()); R["share_built_after_2000"] = round(float((df["YearBuilt"] >= 2000).mean()), 3)
R["mosold_peak"] = int(df["MoSold"].value_counts().idxmax()); R["mosold_peak_share"] = round(float(df["MoSold"].value_counts(normalize=True).max()), 3)
R["share_no_bsmt"] = round(float((df["TotalBsmtSF"] == 0).mean()), 3); R["share_no_garage"] = round(float((df["GarageArea"] == 0).mean()), 3)


# %% [code] eda_corr
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
corr.head(12).iloc[::-1].plot.barh(ax=ax[0], color="#4C72B0")
ax[0].set_title("Pearson correlation with log price (top 12 numeric features)")
ax[0].set_xlabel("r")
sel = df[num_cols].skew().abs().sort_values(ascending=False).head(12).index
ax[1].barh(sel[::-1], df[sel].skew().abs()[::-1], color="#C44E52")
ax[1].set_xscale("log"); ax[1].set_title("|skewness| of the 12 most skewed numeric features (log axis)")
ax[1].set_xticks([1, 3, 10, 30]); ax[1].set_xticklabels(["1", "3", "10", "30"]); ax[1].minorticks_off()
plt.tight_layout(); plt.savefig(f"{FIG}/fig_corr_skew.png"); plt.show()


# %% [code] eda_anomalies
# anomalies: the two very large houses that sold cheaply (partial sales)
anom = df[(df["GrLivArea"] > 4000) & (y_price < 300000)]
R["anomaly_ids"] = (anom.index + 1).tolist()          # Id = index + 1
R["anomaly_sale_condition"] = anom["SaleCondition"].tolist()
R["anomaly_grlivarea"] = anom["GrLivArea"].tolist()
R["anomaly_prices"] = y_price[anom.index].tolist()
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4))
ax[0].scatter(df["GrLivArea"], y_price / 1000, s=6, alpha=0.5)
ax[0].scatter(anom["GrLivArea"], y_price[anom.index] / 1000, s=40, color="red", label="partial sales")
ax[0].set_xlabel("GrLivArea (sq ft)"); ax[0].set_ylabel("SalePrice (thousand USD)"); ax[0].legend()
ax[0].set_title("Living area vs. price")
df.assign(price=y_price / 1000).boxplot(column="price", by="OverallQual", ax=ax[1], grid=False)
ax[1].set_title("Price by OverallQual"); ax[1].set_xlabel("OverallQual (1-10)"); ax[1].set_ylabel("")
plt.suptitle("")
yr = pd.crosstab(df["YrSold"], df["MoSold"]).sum(axis=1)
ax[2].bar(yr.index.astype(str), yr.values, color="#8172B2"); ax[2].set_title("Sales per year (2010 is partial)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig_anomalies.png"); plt.show()
R["sales_2010"] = int(yr.loc[2010]); R["sales_other_mean"] = round(float(yr.drop(2010).mean()), 1)
R["utilities_allpub"] = int((df["Utilities"] == "AllPub").sum())
R["n_pools"] = int((df["PoolArea"] > 0).sum())
R["dup_rows"] = int(df.duplicated().sum())
R["negative_cells"] = int((df[num_cols] < 0).sum().sum())
R["garage_yr_future"] = int((df["GarageYrBlt"] > df["YrSold"]).sum())
R["remod_before_built"] = int((df["YearRemodAdd"] < df["YearBuilt"]).sum())
print(f"Anomalous houses: Id {R['anomaly_ids'][0]} and Id {R['anomaly_ids'][1]}, both recorded as '{R['anomaly_sale_condition'][0]}' sales.")
print(f"Most skewed feature: {R['most_skewed']} (skewness {R['most_skewed_val']}); {R['n_skewed_numeric']} numeric features have absolute skewness above 0.75.")
print("Most collinear pairs: " + "; ".join(f"{a} and {b} (r = {v:.2f})" for a, b, v in R["top_collinear"][:3]) + ".")

# %% [code] split
# ---- Hold-out split used for the final Part 3 comparison ----------------
# 80 % development set (model and feature-engineering decisions, by repeated
# cross-validation) / 20 % hold-out set touched once at the end.  The split
# is stratified by price decile so that both sets cover the whole price range.
PREMIUM = 250_000
y_log = np.log1p(y_price)
y_cls = (y_price > PREMIUM).astype(int)
decile = pd.qcut(y_price, 10, labels=False)
idx_dev, idx_hold = train_test_split(np.arange(len(df)), test_size=0.2,
                                     random_state=SEED, stratify=decile)
X_dev, X_hold = df.iloc[idx_dev].reset_index(drop=True), df.iloc[idx_hold].reset_index(drop=True)
ylog_dev, ylog_hold = y_log.iloc[idx_dev].to_numpy(), y_log.iloc[idx_hold].to_numpy()
ycls_dev, ycls_hold = y_cls.iloc[idx_dev].to_numpy(), y_cls.iloc[idx_hold].to_numpy()
R["n_dev"], R["n_hold"] = int(len(idx_dev)), int(len(idx_hold))
R["premium_threshold"] = PREMIUM
R["premium_share_all"] = round(float(y_cls.mean()), 4)
R["premium_n_all"] = int(y_cls.sum())
R["premium_share_dev"] = round(float(ycls_dev.mean()), 4)
R["premium_share_hold"] = round(float(ycls_hold.mean()), 4)
R["premium_n_dev"] = int(ycls_dev.sum()); R["premium_n_hold"] = int(ycls_hold.sum())
R["imbalance_ratio"] = round(float((1 - y_cls.mean()) / y_cls.mean()), 2)
print(f"development set n = {R['n_dev']}, hold-out n = {R['n_hold']}")
print(f"premium homes (> ${PREMIUM:,}): {R['premium_n_all']} of {len(df)} = {R['premium_share_all']:.1%}; "
      f"imbalance ratio {R['imbalance_ratio']}:1")

# %% [code] transformers
# ---- Feature-engineering building blocks (all fitted inside CV folds) -----
QUAL5 = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
ORDINAL_MAPS = {
    **{c: QUAL5 for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                          "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]},
    "BsmtExposure": {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0},
    "BsmtFinType1": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "BsmtFinType2": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "Functional": {"Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4, "Maj1": 3, "Maj2": 2, "Sev": 1, "Sal": 0},
    "GarageFinish": {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0},
    "Fence": {"GdPrv": 4, "MnPrv": 3, "GdWo": 2, "MnWw": 1, "None": 0},
    "PavedDrive": {"Y": 2, "P": 1, "N": 0},
    "LandSlope": {"Gtl": 2, "Mod": 1, "Sev": 0},
    "LotShape": {"Reg": 3, "IR1": 2, "IR2": 1, "IR3": 0},
    "Utilities": {"AllPub": 3, "NoSewr": 2, "NoSeWa": 1, "ELO": 0},
}
KNN_HELPERS = ["LotFrontage", "LotArea", "1stFlrSF", "GrLivArea", "YearBuilt", "OverallQual"]


class DomainCleaner(BaseEstimator, TransformerMixin):
    """Domain-informed cleaning.  domain=False reproduces the 'original
    features' baseline: categorical NaN -> level 'NA', numeric NaN -> median.
    domain=True encodes the data dictionary: structural NA -> 'None'/0,
    GarageYrBlt -> YearBuilt when there is no garage, MasVnrArea -> 0 when
    the veneer type is missing, Electrical -> mode, LotFrontage -> `lot`
    strategy (mean, median, knn, or neighborhood median), MSSubClass -> string."""
    def __init__(self, domain=True, lot="median"):
        self.domain, self.lot = domain, lot
    def fit(self, X, y=None):
        X = X.copy()
        self.num_ = X.select_dtypes(include="number").columns.tolist()
        self.medians_ = X[self.num_].median()
        self.means_ = X[self.num_].mean()
        if self.domain:
            self.elec_mode_ = X["Electrical"].mode().iloc[0]
            self.nbhd_med_ = X.groupby("Neighborhood")["LotFrontage"].median()
            if self.lot == "knn":
                self.scaler_ = StandardScaler().fit(X[KNN_HELPERS])
                self.knn_ = KNNImputer(n_neighbors=5, weights="distance").fit(
                    self.scaler_.transform(X[KNN_HELPERS]))
        return self
    def transform(self, X):
        X = X.copy()
        if not self.domain:
            for c in X.columns:
                if c in self.num_:
                    X[c] = X[c].fillna(self.medians_[c])
                else:
                    X[c] = X[c].fillna("NA")
            return X
        for c in STRUCTURAL_NA:
            X[c] = X[c].fillna("None")
        X["MasVnrType"] = X["MasVnrType"].fillna("None")
        X.loc[X["MasVnrType"] == "None", "MasVnrArea"] = X.loc[X["MasVnrType"] == "None", "MasVnrArea"].fillna(0)
        X["MasVnrArea"] = X["MasVnrArea"].fillna(self.medians_["MasVnrArea"])
        X["GarageYrBlt"] = X["GarageYrBlt"].fillna(X["YearBuilt"])
        X["Electrical"] = X["Electrical"].fillna(self.elec_mode_)
        lf = X["LotFrontage"]
        if self.lot == "mean":
            X["LotFrontage"] = lf.fillna(self.means_["LotFrontage"])
        elif self.lot == "median":
            X["LotFrontage"] = lf.fillna(self.medians_["LotFrontage"])
        elif self.lot == "nbhd_median":
            fill = X["Neighborhood"].map(self.nbhd_med_).fillna(self.medians_["LotFrontage"])
            X["LotFrontage"] = lf.fillna(fill)
        elif self.lot == "knn":
            Z = self.knn_.transform(self.scaler_.transform(X[KNN_HELPERS]))
            Z = self.scaler_.inverse_transform(Z)
            X["LotFrontage"] = np.where(lf.isna(), Z[:, 0], lf)
        for c in self.num_:                      # safety net (should be no-op)
            X[c] = X[c].fillna(self.medians_[c])
        X["MSSubClass"] = X["MSSubClass"].astype(str)
        for c in X.columns:
            if c not in self.num_:
                X[c] = X[c].fillna("None")
        return X


class OrdinalMapper(BaseEstimator, TransformerMixin):
    """Map ordered quality/condition scales to integers (data dictionary order)."""
    def fit(self, X, y=None):
        self.cols_ = [c for c in ORDINAL_MAPS if c in X.columns]
        return self
    def transform(self, X):
        X = X.copy()
        for c in self.cols_:
            X[c] = X[c].map(ORDINAL_MAPS[c]).fillna(0).astype(float)
        return X


class FeatureCreator(BaseEstimator, TransformerMixin):
    """Domain-knowledge features: totals, ages, indicators, interactions,
    a quadratic term and a cyclic encoding of the sale month.
    `groups` restricts the created columns to the named families (for ablations)."""
    GROUPS = {"totals": ["TotalSF", "TotalBath", "TotalPorchSF"],
              "ages": ["HouseAge", "RemodAge", "GarageAge"],
              "interactions": ["QualxSF", "QualxAge", "GrLivArea_sq", "OverallQual_sq"],
              "indicators": ["HasPool", "HasGarage", "HasBsmt", "HasFireplace", "Has2ndFlr", "Remodeled", "IsNew"],
              "cyclic": ["MoSold_sin", "MoSold_cos", "RoomsPerArea"]}
    CREATED = sum(GROUPS.values(), [])
    def __init__(self, groups=None):
        self.groups = groups
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        X["TotalSF"] = X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]
        X["TotalBath"] = X["FullBath"] + 0.5 * X["HalfBath"] + X["BsmtFullBath"] + 0.5 * X["BsmtHalfBath"]
        X["HouseAge"] = (X["YrSold"] - X["YearBuilt"]).clip(lower=0)
        X["RemodAge"] = (X["YrSold"] - X["YearRemodAdd"]).clip(lower=0)
        X["GarageAge"] = (X["YrSold"] - X["GarageYrBlt"]).clip(lower=0)
        X["TotalPorchSF"] = X["OpenPorchSF"] + X["EnclosedPorch"] + X["3SsnPorch"] + X["ScreenPorch"] + X["WoodDeckSF"]
        X["HasPool"] = (X["PoolArea"] > 0).astype(float)
        X["HasGarage"] = (X["GarageArea"] > 0).astype(float)
        X["HasBsmt"] = (X["TotalBsmtSF"] > 0).astype(float)
        X["HasFireplace"] = (X["Fireplaces"] > 0).astype(float)
        X["Has2ndFlr"] = (X["2ndFlrSF"] > 0).astype(float)
        X["Remodeled"] = (X["YearRemodAdd"] != X["YearBuilt"]).astype(float)
        X["IsNew"] = (X["YrSold"] == X["YearBuilt"]).astype(float)
        X["QualxSF"] = X["OverallQual"] * X["TotalSF"]
        X["QualxAge"] = X["OverallQual"] * X["HouseAge"]
        X["GrLivArea_sq"] = X["GrLivArea"] ** 2
        X["OverallQual_sq"] = X["OverallQual"] ** 2
        X["MoSold_sin"] = np.round(np.sin(2 * np.pi * X["MoSold"] / 12), 6)   # rounded: sin(pi/6) == sin(5pi/6) exactly
        X["MoSold_cos"] = np.round(np.cos(2 * np.pi * X["MoSold"] / 12), 6)
        X["RoomsPerArea"] = X["TotRmsAbvGrd"] / X["GrLivArea"].clip(lower=1) * 1000
        if self.groups is not None:
            keep = sum((self.GROUPS[g] for g in self.groups), [])
            X = X.drop(columns=[c for c in self.CREATED if c not in keep])
        return X


class SkewLog1p(BaseEstimator, TransformerMixin):
    """log(1 + x) for non-negative numeric columns whose |skewness| > threshold
    on the training fold (Box & Cox, 1964 motivation; log1p is the lambda -> 0
    member of the family shifted by one)."""
    NEVER = {"MoSold_sin", "MoSold_cos", "YrSold", "YearBuilt", "YearRemodAdd", "GarageYrBlt"}
    def __init__(self, threshold=0.75):
        self.threshold = threshold
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        sk = X.skew()
        self.cols_ = [c for c in X.columns if abs(sk[c]) > self.threshold
                      and (X[c] >= 0).all() and X[c].nunique() > 2 and c not in self.NEVER]
        return self
    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in self.cols_:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X
    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)


class PermutationSelector(BaseEstimator, TransformerMixin):
    """Model-based selection: fit a gradient-boosting model on 70 % of the
    training fold, score permutation importance on the other 30 %, keep top k.
    Importances are cached per training matrix so that different k reuse them."""
    _cache = {}
    def __init__(self, k=40, random_state=0):
        self.k, self.random_state = k, random_state
    def fit(self, X, y):
        X = np.ascontiguousarray(np.asarray(X, dtype=float)); y = np.asarray(y, dtype=float)
        key = (hashlib.sha1(X.tobytes()).hexdigest(), hashlib.sha1(y.tobytes()).hexdigest(), self.random_state)
        if key not in PermutationSelector._cache:
            rs = np.random.RandomState(self.random_state)
            n = len(X); perm = rs.permutation(n); cut = int(0.7 * n)
            tr, va = perm[:cut], perm[cut:]
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=self.random_state)
            m.fit(X[tr], y[tr])
            pi = permutation_importance(m, X[va], y[va], n_repeats=5, random_state=self.random_state)
            PermutationSelector._cache[key] = pi.importances_mean
        self.importances_ = PermutationSelector._cache[key]
        self.support_ = np.argsort(-self.importances_)[:min(self.k, X.shape[1])]
        return self
    def transform(self, X):
        return np.asarray(X)[:, self.support_]


def make_prep(domain=True, lot="median", ordinal=True, create=True, skew=True,
              scaler="standard", te=False, min_freq=None, groups=None):
    """Build the preprocessing part of a pipeline from stage switches."""
    steps = [("clean", DomainCleaner(domain=domain, lot=lot))]
    if ordinal:
        steps.append(("ordinal", OrdinalMapper()))
    if create:
        steps.append(("create", FeatureCreator(groups=groups)))
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if skew:
        num_steps.append(("skew", SkewLog1p()))
    if scaler == "standard":
        num_steps.append(("scale", StandardScaler()))
    elif scaler == "minmax":
        num_steps.append(("scale", MinMaxScaler()))
    elif scaler == "robust":
        num_steps.append(("scale", RobustScaler()))
    num_pipe = Pipeline(num_steps).set_output(transform="pandas")
    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist" if min_freq else "ignore",
                        min_frequency=min_freq, sparse_output=False)
    transformers = [("num", num_pipe, make_column_selector(dtype_include="number"))]
    if te:
        te_cols = ["Neighborhood", "MSSubClass", "Exterior1st", "Exterior2nd"] if domain else ["Neighborhood"]
        transformers.append(("te", TargetEncoder(target_type="continuous", random_state=SEED), te_cols))
        transformers.append(("cat", ohe, make_column_selector(dtype_exclude="number", pattern=f"^(?!(?:{'|'.join(te_cols)})$)")))
    else:
        transformers.append(("cat", ohe, make_column_selector(dtype_exclude="number")))
    ct = ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")
    steps.append(("encode", ct))
    return Pipeline(steps)


def ridge_model():
    return RidgeCV(alphas=np.logspace(-2, 3, 30))


def hgb_model(seed=0):
    return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=200 if FAST else 600,
                                         max_leaf_nodes=15, min_samples_leaf=10,
                                         l2_regularization=1.0, random_state=seed)



# %% [code] cv_protocol
# ---- Evaluation protocol --------------------------------------------------
# Repeated 5-fold CV on the development set.  The same folds are used for every
# configuration so that differences between configurations are paired.
cv_reg = RepeatedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=SEED)
FOLDS_REG = list(cv_reg.split(X_dev))
cv_cls = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=SEED)
FOLDS_CLS = list(cv_cls.split(X_dev, ycls_dev))
R["cv_splits"], R["cv_repeats"], R["cv_folds_total"] = 5, N_REPEATS, len(FOLDS_REG)


def rmsle_from_log(ylog_true, ylog_pred):
    return float(np.sqrt(mean_squared_error(ylog_true, ylog_pred)))


OUTLIER_SQFT = 4000     # De Cock (2011) recommends removing houses above 4,000 sq ft
def train_rows(X, idx, drop):
    """Training-fold indices, optionally without the outlying houses.  Test rows are never removed."""
    if not drop:
        return idx
    return idx[X.iloc[idx]["GrLivArea"].to_numpy() <= OUTLIER_SQFT]

def eval_reg(pipe, X=X_dev, y=ylog_dev, folds=FOLDS_REG, drop=False):
    """Fit/predict on each fold; return per-fold RMSLE, R2 (log scale), MAE in USD, n features."""
    out = {"rmsle": [], "rmsle_regular": [], "r2": [], "mae_usd": [], "n_feat": [], "fit_s": [], "pred": [], "te": []}
    for tr, te in folds:
        tr = train_rows(X, tr, drop)
        m = clone(pipe); t0 = time.time()
        m.fit(X.iloc[tr], y[tr]); out["fit_s"].append(time.time() - t0)
        p = m.predict(X.iloc[te]); out["pred"].append(p); out["te"].append(te)
        out["rmsle"].append(rmsle_from_log(y[te], p))
        reg = X.iloc[te]["GrLivArea"].to_numpy() <= OUTLIER_SQFT      # test rows that are regular sales
        out["rmsle_regular"].append(rmsle_from_log(y[te][reg], p[reg]))
        out["r2"].append(float(r2_score(y[te], p)))
        out["mae_usd"].append(float(mean_absolute_error(np.expm1(y[te]), np.expm1(p))))
        out["n_feat"].append(int(_n_features_in_model(m)))
    return out


def _n_features_in_model(fitted_pipe):
    """Number of columns entering the final estimator."""
    est = fitted_pipe.steps[-1][1]
    for attr in ("n_features_in_",):
        if hasattr(est, attr):
            return getattr(est, attr)
    return np.nan


def summarize(res, key="rmsle"):
    a = np.asarray(res[key]); return float(a.mean()), float(a.std(ddof=1))


def paired_diff(res_a, res_b, key="rmsle", n_splits=5):
    """Mean paired difference a - b over the same folds with a Nadeau-Bengio
    corrected standard error (rho = n_test/n_train = 1/(k-1) for k-fold)."""
    d = np.asarray(res_a[key]) - np.asarray(res_b[key]); J = len(d)
    rho = 1.0 / (n_splits - 1)
    se = float(np.sqrt((1.0 / J + rho) * d.var(ddof=1))) if J > 1 else float("nan")
    t = d.mean() / se if se > 0 else float("nan")
    half = stats.t.ppf(0.975, J - 1) * se
    return {"diff": float(d.mean()), "se": se, "t": float(t),
            "ci_lo": float(d.mean() - half), "ci_hi": float(d.mean() + half),
            "p": float(2 * stats.t.sf(abs(t), J - 1)) if se > 0 else float("nan")}

RES = {}   # name -> per-fold results
RUN_LOG = []
def run(name, pipe, verbose=False, **kw):
    """Evaluate a configuration on the common folds and store its per-fold results."""
    t0 = time.time(); RES[name] = eval_reg(pipe, **kw); RUN_LOG.append((name, time.time() - t0))
    if verbose:
        m, s = summarize(RES[name]); mae = np.mean(RES[name]["mae_usd"])
        print(f"{name:<38s} RMSLE {m:.4f}±{s:.4f}  reg {np.mean(RES[name]['rmsle_regular']):.4f}  MAE ${mae:>6,.0f}  p={int(np.median(RES[name]['n_feat'])):>3d}  {time.time()-t0:4.0f}s")
    return RES[name]

def paired_regular(res_a, res_b, n_splits=5):
    """Paired difference on the regular-sales RMSLE."""
    return paired_diff({"x": res_a["rmsle_regular"]}, {"x": res_b["rmsle_regular"]}, key="x", n_splits=n_splits)



# classifiers used in Part 2.6 (timing) and Part 2.7
def logit_model(cw=None):
    return LogisticRegressionCV(Cs=np.logspace(-2, 2, 6), cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                                scoring="neg_log_loss", max_iter=3000, class_weight=cw, random_state=SEED)
def rf_model(cw=None):
    return RandomForestClassifier(n_estimators=100 if FAST else 300, min_samples_leaf=2, class_weight=cw, random_state=SEED, n_jobs=-1)

# %% [code] stage_ladder
# ---- Part 2 / Part 3 core experiment: the feature-engineering ladder ------
# S0 original features (minimal cleaning)  ->  S1 domain imputation
# -> S2 ordinal + one-hot encoding -> S3 feature creation -> S4 skew + scaling
STAGES = {
    "S0 original":            dict(domain=False, ordinal=False, create=False, skew=False, scaler=None),
    "S1 +domain imputation":  dict(domain=True,  ordinal=False, create=False, skew=False, scaler=None),
    "S2 +ordinal encoding":   dict(domain=True,  ordinal=True,  create=False, skew=False, scaler=None),
    "S3 +feature creation":   dict(domain=True,  ordinal=True,  create=True,  skew=False, scaler=None),
    "S4 +log-skew & scaling": dict(domain=True,  ordinal=True,  create=True,  skew=True,  scaler="standard"),
    "S5 +outlier removal":    dict(domain=True,  ordinal=True,  create=True,  skew=True,  scaler="standard"),
}
DROP = {s: s.startswith("S5") for s in STAGES}      # S5 drops the > 4,000 sq ft houses from TRAINING folds only
R["n_outlier_train_rows"] = int((X_dev["GrLivArea"] > OUTLIER_SQFT).sum())
R["n_outlier_hold_rows"] = int((X_hold["GrLivArea"] > OUTLIER_SQFT).sum())
for stage, kw in STAGES.items():
    run(f"ridge | {stage}", Pipeline([("prep", make_prep(**kw)), ("model", ridge_model())]), drop=DROP[stage])
for stage, kw in STAGES.items():
    run(f"hgb | {stage}", Pipeline([("prep", make_prep(**kw)), ("model", hgb_model())]), drop=DROP[stage])
FINAL = STAGES["S5 +outlier removal"]      # the engineered configuration used from here on
S4 = FINAL                                  # short alias used by the experiments below
R["width_S4"] = int(np.median(RES["ridge | S5 +outlier removal"]["n_feat"]))   # width of the engineered matrix
dev_keep = train_rows(X_dev, np.arange(len(X_dev)), True)   # development rows without the > 4,000 sq ft houses

ladder = []
for model in ["ridge", "hgb"]:
    base = RES[f"{model} | S0 original"]; prev = None
    for stage in STAGES:
        r = RES[f"{model} | {stage}"]; m, s = summarize(r)
        pdiff = paired_diff(r, base); preg = paired_regular(r, base)
        row = {"model": model, "stage": stage, "rmsle_mean": m, "rmsle_sd": s,
               "rmsle_regular": float(np.mean(r["rmsle_regular"])), "rmsle_regular_sd": float(np.std(r["rmsle_regular"], ddof=1)),
               "r2_mean": float(np.mean(r["r2"])), "mae_usd": float(np.mean(r["mae_usd"])),
               "n_feat": int(np.median(r["n_feat"])), "diff_vs_S0": pdiff["diff"],
               "ci_lo": pdiff["ci_lo"], "ci_hi": pdiff["ci_hi"], "p": pdiff["p"],
               "reg_diff_vs_S0": preg["diff"], "reg_ci_lo": preg["ci_lo"], "reg_ci_hi": preg["ci_hi"]}
        if prev is not None:
            d1 = paired_diff(r, prev); d2 = paired_regular(r, prev)
            row.update({"diff_vs_prev": d1["diff"], "prev_ci_lo": d1["ci_lo"], "prev_ci_hi": d1["ci_hi"],
                        "reg_diff_vs_prev": d2["diff"], "reg_prev_ci_lo": d2["ci_lo"], "reg_prev_ci_hi": d2["ci_hi"]})
        ladder.append(row); prev = r
ladder = pd.DataFrame(ladder)
R["ladder"] = ladder.to_dict(orient="records")


fig, ax = plt.subplots(figsize=(8.5, 3.6))
for i, (model, col, lab) in enumerate([("ridge", "#4C72B0", "Ridge regression"), ("hgb", "#DD8452", "Gradient boosting (HGB)")]):
    sub = ladder[ladder.model == model]
    ax.errorbar(np.arange(len(sub)) + (i - 0.5) * 0.12, sub.rmsle_mean, yerr=sub.rmsle_sd, fmt="o-", color=col, label=lab, capsize=3)
ax.set_xticks(range(len(STAGES))); ax.set_xticklabels([s.replace(" +", "\n+") for s in STAGES], fontsize=8)
ax.set_ylabel("RMSLE (cross-validated, mean ± SD)"); ax.set_title("Feature-engineering ladder: cumulative stages")
ax.legend(); plt.tight_layout(); plt.savefig(f"{FIG}/fig_ladder.png"); plt.show()

# %% [code] selection
# ---- Part 2.1: feature selection ----------------------------------------
# Four selectors, each fitted inside the training fold, on the S4 matrix:
# F-test (= Pearson correlation ranking), mutual information (KSG estimator),
# L1/lasso coefficient ranking, and permutation importance of a boosting model.
KS = [10, 20, 40, 80]
def selector(kind, k):
    if kind == "f_test":
        return SelectKBest(f_regression, k=k)
    if kind == "mutual_info":
        return SelectKBest(lambda X, y: mutual_info_regression(X, y, random_state=SEED), k=k)
    if kind == "lasso":
        return SelectFromModel(LassoCV(cv=5, alphas=40, max_iter=50000, random_state=SEED), threshold=-np.inf, max_features=k)
    if kind == "permutation":
        return PermutationSelector(k=k, random_state=SEED)
SEL = []
for kind in ["f_test", "mutual_info", "lasso", "permutation"]:
    for k in KS:
        for model, mk in [("ridge", ridge_model), ("hgb", hgb_model)]:
            r = run(f"{model} | select {kind} k={k}", Pipeline([("prep", make_prep(**S4)), ("select", selector(kind, k)), ("model", mk())]), drop=True)
            m, s = summarize(r); SEL.append({"model": model, "selector": kind, "k": k, "rmsle_mean": m, "rmsle_sd": s, "mae_usd": float(np.mean(r["mae_usd"]))})
sel_tab = pd.DataFrame(SEL)
full = {m: summarize(RES[f"{m} | S5 +outlier removal"])[0] for m in ["ridge", "hgb"]}
R["selection"] = sel_tab.to_dict(orient="records"); R["full_rmsle"] = full
print(f"Cross-validated RMSLE by selector and k; with all engineered columns: ridge {full['ridge']:.4f}, boosting {full['hgb']:.4f}.")
display(sel_tab.pivot_table(index=["selector", "k"], columns="model", values="rmsle_mean").round(4).rename(columns={"hgb": "boosting"}).rename_axis(columns="RMSLE by learner"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
for a, model in zip(ax, ["ridge", "hgb"]):
    for kind, col in zip(["f_test", "mutual_info", "lasso", "permutation"], ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]):
        sub = sel_tab[(sel_tab.model == model) & (sel_tab.selector == kind)]
        a.plot(sub.k, sub.rmsle_mean, "o-", color=col, label=kind)
    a.axhline(full[model], color="k", ls="--", lw=1, label=f"all {R['width_S4']} features")
    a.set_xscale("log", base=2); a.set_xticks(KS); a.set_xticklabels(KS); a.set_xlabel("k features kept")
    a.set_title(f"{'Ridge' if model=='ridge' else 'Gradient boosting'}: RMSLE vs. number of selected features"); a.set_ylabel("RMSLE")
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{FIG}/fig_selection.png"); plt.show()
# which features are selected most consistently (lasso, k = 20) across folds?
counts = {}
for tr, te in FOLDS_REG:
    tr = train_rows(X_dev, tr, True)
    p = Pipeline([("prep", make_prep(**S4)), ("select", selector("lasso", 20))]).fit(X_dev.iloc[tr], ylog_dev[tr])
    names = p.named_steps["prep"].named_steps["encode"].get_feature_names_out()[p.named_steps["select"].get_support()]
    for n in names: counts[n] = counts.get(n, 0) + 1
stable = pd.Series(counts).sort_values(ascending=False)
R["lasso20_stable"] = [(k, int(v)) for k, v in stable.head(20).items()]
R["lasso20_always"] = int((stable == len(FOLDS_REG)).sum())
R["lasso20_union"] = int(len(stable))
print(f"Lasso, k = 20: {R['lasso20_always']} columns selected in every fold; union over folds = {R['lasso20_union']} columns.")
best_sel = sel_tab.loc[sel_tab.groupby("model")["rmsle_mean"].idxmin()]
R["best_selection"] = best_sel.to_dict(orient="records")
R["sel_best_vs_full"] = {m: paired_diff(RES[f"{m} | select {row['selector']} k={row['k']}"], RES[f"{m} | S5 +outlier removal"]) for m, row in best_sel.set_index("model").iterrows()}

# %% [code] selection_leak
# ---- Selection outside vs. inside cross-validation ------------------------
# k = 20 features chosen by the F-test on ALL development rows (leaky) vs. inside each fold.
Zall = make_prep(**S4).fit(X_dev.iloc[dev_keep], ylog_dev[dev_keep]).transform(X_dev.iloc[dev_keep])
sel_all = SelectKBest(f_regression, k=20).fit(Zall, ylog_dev[dev_keep])
keep = Zall.columns[sel_all.get_support()].tolist()
class KeepCols(BaseEstimator, TransformerMixin):
    def __init__(self, cols): self.cols = cols
    def fit(self, X, y=None): return self
    def transform(self, X): return pd.DataFrame(X)[self.cols]
run("ridge | select f_test k=20 OUTSIDE CV", Pipeline([("prep", make_prep(**S4)), ("keep", KeepCols(keep)), ("model", ridge_model())]), drop=True)
R["sel_leak_outside"] = summarize(RES["ridge | select f_test k=20 OUTSIDE CV"])[0]
R["sel_leak_inside"] = summarize(RES["ridge | select f_test k=20"])[0]
R["sel_leak_ci"] = paired_diff(RES["ridge | select f_test k=20 OUTSIDE CV"], RES["ridge | select f_test k=20"])
print(f"F-test selection of 20 columns, ridge: chosen on all development rows {R['sel_leak_outside']:.4f} vs. inside each fold {R['sel_leak_inside']:.4f} "
      f"(paired difference {R['sel_leak_ci']['diff']:+.4f} [{R['sel_leak_ci']['ci_lo']:+.4f}, {R['sel_leak_ci']['ci_hi']:+.4f}])")

# %% [code] pca
# ---- Part 2.2: feature extraction with PCA ------------------------------
prep_fit = make_prep(**S4).fit(X_dev.iloc[dev_keep], ylog_dev[dev_keep])
Z = prep_fit.transform(X_dev.iloc[dev_keep]); y_keep = ylog_dev[dev_keep]
pca_full = PCA(random_state=SEED).fit(Z)
cum = np.cumsum(pca_full.explained_variance_ratio_)
R["pca_total_dims"] = int(Z.shape[1])
R["pca_k_for"] = {str(v): int(np.searchsorted(cum, v) + 1) for v in [0.5, 0.8, 0.9, 0.95, 0.99]}
R["pca_pc1_share"] = round(float(pca_full.explained_variance_ratio_[0]), 4)
# PC1 loadings: which original columns dominate?
load = pd.Series(pca_full.components_[0], index=Z.columns)
R["pca_pc1_top_loadings"] = [(k, round(float(load[k]), 3)) for k in load.abs().sort_values(ascending=False).head(6).index]
# correlation between each PC score and the target: is variance the same as relevance?
scores = pca_full.transform(Z)
pc_corr = np.array([abs(np.corrcoef(scores[:, j], y_keep)[0, 1]) for j in range(min(60, scores.shape[1]))])
R["pca_corr_rank_of_best_pc"] = int(np.argmax(pc_corr) + 1)
R["pca_pc1_corr"] = round(float(pc_corr[0]), 3); R["pca_best_pc_corr"] = round(float(pc_corr.max()), 3)
R["pca_npcs_corr_gt_0p3"] = int((pc_corr > 0.3).sum())
PC = []
for v in [0.8, 0.9, 0.95, 0.99]:
    for model, mk in [("ridge", ridge_model), ("hgb", hgb_model)]:
        r = run(f"{model} | PCA {v:.0%} variance", Pipeline([("prep", make_prep(**S4)), ("pca", PCA(n_components=v, random_state=SEED)), ("model", mk())]), drop=True)
        m, s = summarize(r); PC.append({"model": model, "variance_kept": f"{v:.0%}", "variance_num": v, "n_components": int(np.median(r["n_feat"])), "rmsle_mean": m, "rmsle_sd": s, "mae_usd": float(np.mean(r["mae_usd"]))})
# numeric-only PCA (dummies pass through) as the variant that respects variable types
num_sel = make_column_selector(dtype_include="number")
def make_prep_pca_numeric(v=0.95):
    kw = dict(S4)
    p = make_prep(**kw)
    ct = p.named_steps["encode"]
    num_pipe = Pipeline(ct.transformers[0][1].steps + [("pca", PCA(n_components=v, random_state=SEED))])
    ct2 = ColumnTransformer([("num", num_pipe, num_sel), ("cat", ct.transformers[1][1], make_column_selector(dtype_exclude="number"))], verbose_feature_names_out=False)
    return Pipeline(p.steps[:-1] + [("encode", ct2)])
for model, mk in [("ridge", ridge_model), ("hgb", hgb_model)]:
    r = run(f"{model} | PCA numeric-only 95%", Pipeline([("prep", make_prep_pca_numeric(0.95)), ("model", mk())]), drop=True)
    m, s = summarize(r); PC.append({"model": model, "variance_kept": "95% (numeric block only)", "variance_num": "numeric", "n_components": int(np.median(r["n_feat"])), "rmsle_mean": m, "rmsle_sd": s, "mae_usd": float(np.mean(r["mae_usd"]))})
pca_tab = pd.DataFrame(PC); R["pca"] = pca_tab.to_dict(orient="records")
for m in ["ridge", "hgb"]:
    for v in [0.8, 0.9, 0.95, 0.99]:
        R[f"pca_ci_{m}_{v}"] = paired_diff(RES[f"{m} | PCA {v:.0%} variance"], RES[f"{m} | S5 +outlier removal"])
    R[f"pca_ci_{m}_numeric"] = paired_diff(RES[f"{m} | PCA numeric-only 95%"], RES[f"{m} | S5 +outlier removal"])
display(pca_tab.assign(mae_usd=pca_tab.mae_usd.round(0).astype(int), model=pca_tab.model.replace({"hgb": "boosting"})).set_index(["variance_kept", "model"])[["n_components", "rmsle_mean", "rmsle_sd", "mae_usd"]].rename(columns={"n_components": "components", "rmsle_mean": "RMSLE", "rmsle_sd": "SD", "mae_usd": "MAE (USD)"}).round(4))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(np.arange(1, len(cum) + 1), cum, color="#4C72B0"); ax[0].axhline(0.95, color="grey", ls=":")
ax[0].set_xlabel("number of principal components"); ax[0].set_ylabel("cumulative explained variance"); ax[0].set_title("Cumulative variance explained (engineered matrix)")
ax[1].bar(np.arange(1, 61), pc_corr[:60], color="#55A868"); ax[1].set_xlabel("principal component (first 60)"); ax[1].set_ylabel("|r| with log price"); ax[1].set_title("|correlation| of each component with log price")
plt.tight_layout(); plt.savefig(f"{FIG}/fig_pca.png"); plt.show()

# %% [code] creation_detail
# ---- Part 2.3: which created features matter? ---------------------------
# Permutation importance of the S4 gradient-boosting model on the hold-out set
# (computed once, for interpretation only; selection used the training folds).
final_hgb = Pipeline([("prep", make_prep(**S4)), ("model", hgb_model())]).fit(X_dev.iloc[dev_keep], ylog_dev[dev_keep])
# importance of created features requires the engineered matrix: permute after preprocessing
Zh = final_hgb.named_steps["prep"].transform(X_hold)
pi2 = permutation_importance(final_hgb.named_steps["model"], Zh, ylog_hold, n_repeats=10, random_state=SEED, scoring="neg_root_mean_squared_error")
pi2_s = pd.Series(pi2.importances_mean, index=Zh.columns).sort_values(ascending=False)
created = [c for c in FeatureCreator.CREATED if c in pi2_s.index]
R["created_n"] = len(FeatureCreator.CREATED)
R["pi_top10_engineered"] = [(k, round(float(v), 4)) for k, v in pi2_s.head(10).items()]
R["pi_created_in_top10"] = [c for c in pi2_s.head(10).index if c in created]
R["pi_rank_TotalSF"] = int(np.where(pi2_s.index == "TotalSF")[0][0] + 1)
R["pi_rank_QualxSF"] = int(np.where(pi2_s.index == "QualxSF")[0][0] + 1)
R["pi_rank_HouseAge"] = int(np.where(pi2_s.index == "HouseAge")[0][0] + 1)
fig, ax = plt.subplots(figsize=(8, 3.8))
top = pi2_s.head(15)
ax.barh(top.index[::-1], top.values[::-1], color=["#DD8452" if c in created else "#4C72B0" for c in top.index[::-1]])
ax.set_xscale("log"); ax.set_xlim(left=max(top.values.min() * 0.8, 1e-4))
ax.set_xlabel("increase in RMSLE when the feature is permuted (hold-out, mean of 10 permutations; log axis)")
ax.set_title("Permutation importance, gradient boosting on the engineered matrix (orange = created features)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig_importance.png"); plt.show()

# %% [code] creation_ablation
# Group ablation at stage S4 (training folds include every house, as in the ladder):
#  forward  = S2 + one family of created features only   (stand-alone contribution)
#  backward = S4 minus one family                          (unique contribution given the rest)
S2KW = STAGES["S2 +ordinal encoding"]; S4KW = STAGES["S4 +log-skew & scaling"]
GROUP_LABELS = {"totals": "totals (TotalSF, TotalBath, TotalPorchSF)", "ages": "ages (HouseAge, RemodAge, GarageAge)",
                "interactions": "interactions & squares", "indicators": "indicators", "cyclic": "cyclic month & density"}
ABL = []
for g, label in GROUP_LABELS.items():
    others = [k for k in GROUP_LABELS if k != g]
    for model, mk in [("ridge", ridge_model), ("hgb", hgb_model)]:
        base_S2, base_S4 = RES[f"{model} | S2 +ordinal encoding"], RES[f"{model} | S4 +log-skew & scaling"]
        row = {"model": model, "group": label}
        if model == "ridge":      # forward: S2 plus this group alone
            kw = dict(S2KW); kw["create"] = True
            r = run(f"ridge | S2 + only {g}", Pipeline([("prep", make_prep(**kw, groups=[g])), ("model", mk())]))
            d = paired_diff(r, base_S2); row.update({"forward_delta": d["diff"], "forward_ci_lo": d["ci_lo"], "forward_ci_hi": d["ci_hi"],
                                                     "forward_delta_regular": float(np.mean(r["rmsle_regular"]) - np.mean(base_S2["rmsle_regular"]))})
        r = run(f"{model} | S4 minus {g}", Pipeline([("prep", make_prep(**S4KW, groups=others)), ("model", mk())]))
        d = paired_diff(r, base_S4); row.update({"backward_delta": d["diff"], "backward_ci_lo": d["ci_lo"], "backward_ci_hi": d["ci_hi"],
                                                 "backward_delta_regular": float(np.mean(r["rmsle_regular"]) - np.mean(base_S4["rmsle_regular"]))})
        ABL.append(row)
abl_tab = pd.DataFrame(ABL); R["creation_ablation"] = abl_tab.round(5).to_dict(orient="records")
def _fmt_ci(d, lo, hi): return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
fwd = abl_tab[abl_tab.model == "ridge"].copy()
fwd_show = pd.DataFrame({"forward: S2 + family alone, ridge, Δ RMSLE [95% CI]": [_fmt_ci(a, b, c) for a, b, c in zip(fwd.forward_delta, fwd.forward_ci_lo, fwd.forward_ci_hi)],
                         "forward Δ on regular sales": [f"{v:+.4f}" for v in fwd.forward_delta_regular]}, index=fwd.group)
bwd = abl_tab.pivot(index="group", columns="model", values=["backward_delta", "backward_ci_lo", "backward_ci_hi", "backward_delta_regular"])
bwd_show = pd.DataFrame({f"backward: S4 minus family, {lab}, Δ RMSLE [95% CI]": [_fmt_ci(bwd[("backward_delta", m)][g], bwd[("backward_ci_lo", m)][g], bwd[("backward_ci_hi", m)][g]) for g in bwd.index]
                         for m, lab in [("ridge", "ridge"), ("hgb", "boosting")]}, index=bwd.index)
bwd_show = bwd_show.loc[list(fwd.group)]      # same family order as the forward table
print("Forward ablation (ridge): change in RMSLE when one family of created features is ADDED to S2 (negative = the family helps).")
display(fwd_show)
print("Backward ablation: change in RMSLE when one family is REMOVED from S4 (positive = worse without the family). CI = Nadeau-Bengio 95%.")
display(bwd_show)
R["s3_gain_full_ridge"] = float(summarize(RES["ridge | S3 +feature creation"])[0] - summarize(RES["ridge | S2 +ordinal encoding"])[0])
R["s3_gain_regular_ridge"] = float(np.mean(RES["ridge | S3 +feature creation"]["rmsle_regular"]) - np.mean(RES["ridge | S2 +ordinal encoding"]["rmsle_regular"]))
R["s3_gain_full_hgb"] = float(summarize(RES["hgb | S3 +feature creation"])[0] - summarize(RES["hgb | S2 +ordinal encoding"])[0])
R["s3_gain_regular_hgb"] = float(np.mean(RES["hgb | S3 +feature creation"]["rmsle_regular"]) - np.mean(RES["hgb | S2 +ordinal encoding"]["rmsle_regular"]))


# %% [code] encoding
# ---- Part 2.4: categorical encoding -------------------------------------
# (a) one-hot for everything (S1), (b) ordinal for ordered scales + one-hot for
# nominal (S2), (c) target encoding for high-cardinality nominal columns,
# (d) rare-level grouping (min_frequency), and (e) a leaky target encoding
# fitted on the whole development set before cross-validation.
TE_COLS = ["Neighborhood", "MSSubClass", "Exterior1st", "Exterior2nd"]   # the four high-cardinality columns
run("ridge | S5 + target enc (cross-fitted)", Pipeline([("prep", make_prep(**S4, te=True)), ("model", ridge_model())]), drop=True)
run("ridge | S5 + rare-level grouping (min 10)", Pipeline([("prep", make_prep(**S4, min_freq=10)), ("model", ridge_model())]), drop=True)
run("hgb | S5 + target enc (cross-fitted)", Pipeline([("prep", make_prep(**S4, te=True)), ("model", hgb_model())]), drop=True)
run("hgb | S5 + rare-level grouping (min 10)", Pipeline([("prep", make_prep(**S4, min_freq=10)), ("model", hgb_model())]), drop=True)

# Leaky mean (target) encoding of a high-cardinality key: the mean log price of
# each Neighborhood x MSSubClass combination computed on ALL development rows
# (so each fold's test rows contribute to their own encoding) versus the same
# encoding computed inside each training fold only.
def combo_key(X):
    return X["Neighborhood"].astype(str) + "_" + X["MSSubClass"].astype(str)
R["combo_levels_dev"] = int(combo_key(X_dev).nunique())
R["combo_singletons_dev"] = int((combo_key(X_dev).value_counts() == 1).sum())
class LeakyTE(BaseEstimator, TransformerMixin):
    def __init__(self, mapping): self.mapping = mapping
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = X.copy(); X["Combo_TE"] = combo_key(X).map(self.mapping).astype(float); return X
combo_mean_all = pd.Series(ylog_dev).groupby(combo_key(X_dev).to_numpy()).mean()
run("ridge | S5 + LEAKY target enc", Pipeline([("leak", LeakyTE(combo_mean_all.to_dict())), ("prep", make_prep(**S4)), ("model", ridge_model())]), drop=True)
class FoldTE(BaseEstimator, TransformerMixin):
    def fit(self, X, y): self.map_ = pd.Series(y).groupby(combo_key(X).to_numpy()).mean().to_dict(); self.g_ = float(np.mean(y)); return self
    def transform(self, X):
        X = X.copy(); X["Combo_TE"] = combo_key(X).map(self.map_).fillna(self.g_).astype(float); return X
run("ridge | S5 + fold-wise mean enc", Pipeline([("te", FoldTE()), ("prep", make_prep(**S4)), ("model", ridge_model())]), drop=True)

enc_rows = []
for name in ["ridge | S1 +domain imputation", "ridge | S2 +ordinal encoding", "ridge | S5 +outlier removal",
             "ridge | S5 + target enc (cross-fitted)", "ridge | S5 + rare-level grouping (min 10)",
             "ridge | S5 + fold-wise mean enc", "ridge | S5 + LEAKY target enc",
             "hgb | S1 +domain imputation", "hgb | S2 +ordinal encoding", "hgb | S5 +outlier removal",
             "hgb | S5 + target enc (cross-fitted)", "hgb | S5 + rare-level grouping (min 10)"]:
    r = RES[name]; m, s = summarize(r)
    enc_rows.append({"configuration": name.replace("hgb", "boosting"), "rmsle_mean": m, "rmsle_sd": s, "n_feat": int(np.median(r["n_feat"]))})
enc_tab = pd.DataFrame(enc_rows); R["encoding"] = enc_tab.to_dict(orient="records")
print("Cross-validated RMSLE of the encoding variants (S1, S2 from the ladder; the rest start from S5)")
display(enc_tab.set_index("configuration").rename(columns={"rmsle_mean": "RMSLE", "rmsle_sd": "SD", "n_feat": "columns"}).round(4))
R["te_leak_gain"] = float(summarize(RES["ridge | S5 + fold-wise mean enc"])[0] - summarize(RES["ridge | S5 + LEAKY target enc"])[0])
R["te_leak_ci"] = paired_diff(RES["ridge | S5 + LEAKY target enc"], RES["ridge | S5 + fold-wise mean enc"])
R["te_ci"] = {m: paired_diff(RES[f"{m} | S5 + target enc (cross-fitted)"], RES[f"{m} | S5 +outlier removal"]) for m in ["ridge", "hgb"]}
R["ohe_width_S1"] = int(np.median(RES["ridge | S1 +domain imputation"]["n_feat"]))
R["width_S2"] = int(np.median(RES["ridge | S2 +ordinal encoding"]["n_feat"]))
R["width_rare"] = int(np.median(RES["ridge | S5 + rare-level grouping (min 10)"]["n_feat"]))
R["width_te"] = int(np.median(RES["ridge | S5 + target enc (cross-fitted)"]["n_feat"]))
# unseen levels: how many test-fold rows carry a categorical level absent from the training fold?
unseen = []
for tr, te in FOLDS_REG:
    cnt = 0
    for c in cat_cols:
        seen = set(X_dev[c].iloc[tr].dropna()); cnt += int((~X_dev[c].iloc[te].isin(seen) & X_dev[c].iloc[te].notna()).sum())
    unseen.append(cnt)
R["unseen_level_rows_per_fold"] = float(np.mean(unseen))
print("Mean number of (row, column) cells per test fold whose level is absent from the training fold:", round(R["unseen_level_rows_per_fold"], 1))

# %% [code] imputation
# ---- Part 2.5: imputation strategies for LotFrontage --------------------
# (everything else about missingness is structural and handled by rule)
IMP = {}
for strat in ["mean", "median", "knn", "nbhd_median"]:
    kw = dict(FINAL); kw["lot"] = strat
    IMP[f"ridge | {strat}"] = run(f"ridge | LotFrontage {strat}", Pipeline([("prep", make_prep(**kw)), ("model", ridge_model())]), drop=True)
    IMP[f"hgb | {strat}"] = run(f"hgb | LotFrontage {strat}", Pipeline([("prep", make_prep(**kw)), ("model", hgb_model())]), drop=True)
# how accurate is each imputer at recovering LotFrontage itself?  Mask the
# observed values in the development set, impute, and measure the error.
obs = X_dev["LotFrontage"].notna().to_numpy(); rs = np.random.RandomState(SEED)
mask = obs & (rs.rand(len(X_dev)) < 0.3)
Xm = X_dev.copy(); Xm.loc[mask, "LotFrontage"] = np.nan
imp_err = {}
for strat in ["mean", "median", "knn", "nbhd_median"]:
    c = DomainCleaner(domain=True, lot=strat).fit(Xm)
    rec = c.transform(Xm)["LotFrontage"].to_numpy()
    imp_err[strat] = float(np.sqrt(np.mean((rec[mask] - X_dev["LotFrontage"].to_numpy()[mask]) ** 2)))
R["lotfrontage_masked_n"] = int(mask.sum())
R["imputation"] = {s: {"rmse_lotfrontage": imp_err[s],
                       "ridge_rmsle": summarize(IMP[f"ridge | {s}"])[0], "hgb_rmsle": summarize(IMP[f"hgb | {s}"])[0]}
                   for s in imp_err}
imp_tab = pd.DataFrame(R["imputation"]).T
print(f"LotFrontage imputation: recovery error on {int(mask.sum())} masked values, and downstream cross-validated RMSLE")
display(imp_tab.rename(columns={"rmse_lotfrontage": "RMSE of recovered LotFrontage (ft)", "ridge_rmsle": "ridge RMSLE", "hgb_rmsle": "boosting RMSLE"}).round(4))
R["imputation_best_recovery"] = min(imp_err, key=imp_err.get)
R["imputation_spread_ridge"] = float(imp_tab["ridge_rmsle"].max() - imp_tab["ridge_rmsle"].min())
R["imputation_spread_hgb"] = float(imp_tab["hgb_rmsle"].max() - imp_tab["hgb_rmsle"].min())

# %% [code] scaling
# ---- Part 2.6: normalization and scaling --------------------------------
SC = {}
for sc in [None, "standard", "minmax", "robust"]:
    kw = dict(S4); kw["scaler"] = sc
    SC[f"ridge | {sc}"] = run(f"ridge | scaler={sc}", Pipeline([("prep", make_prep(**kw)), ("model", ridge_model())]), drop=True)
for sc in [None, "standard"]:
    kw = dict(S4); kw["scaler"] = sc
    SC[f"hgb | {sc}"] = run(f"hgb | scaler={sc}", Pipeline([("prep", make_prep(**kw)), ("model", hgb_model())]), drop=True)
R["scaling"] = {k: {"rmsle": summarize(v)[0], "sd": summarize(v)[1], "fit_s": float(np.mean(v["fit_s"]))} for k, v in SC.items()}
R["scaling_ci"] = {sc: paired_diff(SC[f"ridge | {sc}"], SC["ridge | standard"]) for sc in ["None", "minmax", "robust"]}
R["hgb_scale_invariance_maxdiff"] = float(np.max(np.abs(np.asarray(SC["hgb | None"]["rmsle"]) - np.asarray(SC["hgb | standard"]["rmsle"]))))
# prediction-level check of the invariance: how many of the test predictions differ at all?
n_diff = 0; max_pred_diff = 0.0; n_pred = 0; tie_note = ""
for k, (pa, pb) in enumerate(zip(SC["hgb | None"]["pred"], SC["hgb | standard"]["pred"])):
    dif = np.abs(pa - pb); n_pred += len(dif); n_diff += int((dif > 0).sum()); max_pred_diff = max(max_pred_diff, float(dif.max()))
    if (dif > 0).any() and not tie_note:   # explain the first discrepancy: a test value lying exactly on a split threshold
        tr, te = FOLDS_REG[k]; tr = train_rows(X_dev, tr, True); j = int(np.argmax(dif))
        kwa = dict(S4); kwa["scaler"] = None
        Za = make_prep(**kwa).fit(X_dev.iloc[tr], ylog_dev[tr]); Ta = Za.transform(X_dev.iloc[te]); Za = Za.transform(X_dev.iloc[tr])
        for c in Za.columns:
            v = np.sort(Za[c].unique()); a = Ta[c].to_numpy()[j]; i = np.searchsorted(v, a)
            if 0 < i < len(v) and v[i] != a and np.isclose(a, (v[i - 1] + v[i]) / 2):
                tie_note = f"{c} = {a:g} for house Id {int(raw['Id'].iloc[idx_dev[te[j]]])} lies exactly midway between the training values {v[i-1]:g} and {v[i]:g}"
                break
R["hgb_pred_diff_count"], R["hgb_pred_total"], R["hgb_pred_maxdiff"], R["hgb_tie_note"] = n_diff, n_pred, max_pred_diff, tie_note
print(f"gradient boosting, scaled vs unscaled: {n_diff} of {n_pred} test predictions differ (max |diff| = {max_pred_diff:.2e}); {tie_note or 'no threshold tie found'}")
# which ridge penalty was chosen with and without scaling?
alphas = {}
for sc in [None, "standard"]:
    kw = dict(S4); kw["scaler"] = sc
    keep_rows = train_rows(X_dev, np.arange(len(X_dev)), True)
    p = Pipeline([("prep", make_prep(**kw)), ("model", ridge_model())]).fit(X_dev.iloc[keep_rows], ylog_dev[keep_rows])
    alphas[str(sc)] = float(p.named_steps["model"].alpha_)
    if sc == "standard":
        coef = pd.Series(p.named_steps["model"].coef_, index=p.named_steps["prep"].named_steps["encode"].get_feature_names_out())
R["ridge_alpha"] = alphas
R["ridge_top_coef"] = [(k, round(float(v), 4)) for k, v in coef.abs().sort_values(ascending=False).head(8).items()]
R["ridge_top_coef_signed"] = [(k, round(float(coef[k]), 4)) for k, _ in R["ridge_top_coef"]]
print(f"Ridge penalty chosen by inner leave-one-out CV: {alphas['None']:.2f} without scaling, {alphas['standard']:.2f} with standardization.")
print("Cross-validated RMSLE by scaler (ridge: four options; boosting: two, to verify invariance)")
display(pd.DataFrame(R["scaling"]).T.rename(index=lambda s: s.replace("hgb", "boosting")).rename(columns={"rmsle": "RMSLE", "sd": "SD", "fit_s": "fit time (s)"}).round(4))
# does scaling change the training time of an iterative solver?  Logistic regression on the same S5 matrix, with and without the scaler.
_t = {}
for sc in ["standard", None]:
    kw = dict(S4); kw["scaler"] = sc
    t0 = time.time(); Pipeline([("prep", make_prep(**kw)), ("model", logit_model())]).fit(X_dev.iloc[dev_keep], ycls_dev[dev_keep]); _t[str(sc)] = time.time() - t0
R["logit_fit_s_scaled"], R["logit_fit_s_unscaled"] = _t["standard"], _t["None"]
print(f"Logistic regression (inner CV over C) on the S5 matrix: {_t['standard']:.1f} s with standardization, {_t['None']:.1f} s without.")

# %% [code] classification
# ---- RQ2 / Part 2.7: premium-home classification and class imbalance -----
def clf_metrics(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred), "balanced_acc": balanced_accuracy_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, prob), "pr_auc": average_precision_score(y_true, prob),
            "brier": brier_score_loss(y_true, prob), "mean_prob": float(prob.mean())}


def eval_cls(pipe, X=X_dev, y=ycls_dev, folds=FOLDS_CLS, presampled=None, drop=False):
    rows = []; probs = np.zeros((len(folds), len(y))) * np.nan
    for i, (tr, te) in enumerate(folds):
        tr = train_rows(X, tr, drop) if presampled is None else tr
        m = clone(pipe); t0 = time.time()
        if presampled is not None:         # leaky variant: resample before splitting
            Xs, ys = presampled
            m.fit(Xs.iloc[tr], ys[tr]); p = m.predict_proba(Xs.iloc[te])[:, 1]; rows.append(clf_metrics(ys[te], p))
        else:
            m.fit(X.iloc[tr], y[tr]); p = m.predict_proba(X.iloc[te])[:, 1]; rows.append(clf_metrics(y[te], p)); probs[i, te] = p
        rows[-1]["fit_s"] = time.time() - t0
    return pd.DataFrame(rows), probs

CLS = {}; CLS_PROBS = {}
prep_cls_raw = dict(STAGES["S0 original"]); prep_cls_eng = dict(S4)
configs = {
    "logit | original | none": (prep_cls_raw, logit_model, None, None),
    "logit | engineered | none": (prep_cls_eng, logit_model, None, None),
    "logit | engineered | class_weight": (prep_cls_eng, lambda: logit_model("balanced"), None, None),
    "logit | engineered | SMOTE": (prep_cls_eng, logit_model, "smote", None),
    "logit | engineered | undersample": (prep_cls_eng, logit_model, "under", None),
    "rf | original | none": (prep_cls_raw, rf_model, None, None),
    "rf | engineered | none": (prep_cls_eng, rf_model, None, None),
    "rf | engineered | class_weight": (prep_cls_eng, lambda: rf_model("balanced"), None, None),
    "rf | engineered | SMOTE": (prep_cls_eng, rf_model, "smote", None),
    "rf | engineered | undersample": (prep_cls_eng, rf_model, "under", None),
}
for name, (pk, mk, samp, _) in configs.items():
    pk = dict(pk)
    if samp == "smote":
        pipe = ImbPipeline(make_prep(**pk).steps + [("smote", SMOTE(k_neighbors=5, random_state=SEED)), ("model", mk())])
    elif samp == "under":
        pipe = ImbPipeline(make_prep(**pk).steps + [("under", RandomUnderSampler(random_state=SEED)), ("model", mk())])
    else:
        pipe = Pipeline([("prep", make_prep(**pk)), ("model", mk())])
    t0 = time.time(); CLS[name], CLS_PROBS[name] = eval_cls(pipe, drop=("engineered" in name))

# LEAKY SMOTE: oversample the whole development set, then cross-validate
prep_leak = make_prep(**prep_cls_eng).fit(X_dev.iloc[dev_keep], ycls_dev[dev_keep])
Zd = prep_leak.transform(X_dev.iloc[dev_keep])
Zs, ys = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(Zd, ycls_dev[dev_keep])
Zs = pd.DataFrame(Zs, columns=Zd.columns); ys = np.asarray(ys)
folds_leak = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=SEED).split(Zs, ys))
for name, mk in [("logit | engineered | LEAKY SMOTE", logit_model), ("rf | engineered | LEAKY SMOTE", rf_model)]:
    CLS[name], _ = eval_cls(Pipeline([("model", mk())]), folds=folds_leak, presampled=(Zs, ys))
R["smote_resampled_n"] = int(len(ys)); R["smote_resampled_pos"] = int(ys.sum()); R["smote_input_n"] = int(len(dev_keep)); R["smote_input_pos"] = int(ycls_dev[dev_keep].sum())

# threshold tuning as the alternative to resampling: choose the threshold that
# maximizes F1 on the training fold (inner 5-fold predictions), apply to the test fold
def eval_cls_thr(pipe, X=X_dev, y=ycls_dev, folds=FOLDS_CLS):
    rows = []
    for tr, te in folds:
        tr = train_rows(X, tr, True)
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED); oof = np.zeros(len(tr))
        for itr, ite in inner.split(X.iloc[tr], y[tr]):
            m = clone(pipe).fit(X.iloc[tr].iloc[itr], y[tr][itr]); oof[ite] = m.predict_proba(X.iloc[tr].iloc[ite])[:, 1]
        pr, rc, th = precision_recall_curve(y[tr], oof); f1s = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
        thr = float(th[np.argmax(f1s)])
        m = clone(pipe).fit(X.iloc[tr], y[tr]); p = m.predict_proba(X.iloc[te])[:, 1]
        d = clf_metrics(y[te], p, thr); d["threshold"] = thr; rows.append(d)
    return pd.DataFrame(rows)
CLS["logit | engineered | threshold-tuned"] = eval_cls_thr(Pipeline([("prep", make_prep(**prep_cls_eng)), ("model", logit_model())]))
CLS["rf | engineered | threshold-tuned"] = eval_cls_thr(Pipeline([("prep", make_prep(**prep_cls_eng)), ("model", rf_model())]))

cls_tab = pd.DataFrame({k: v.mean() for k, v in CLS.items()}).T
cls_sd = pd.DataFrame({k: v.std(ddof=1) for k, v in CLS.items()}).T
R["classification"] = cls_tab.to_dict(orient="index")
R["classification_sd"] = cls_sd.to_dict(orient="index")
R["majority_accuracy"] = round(float(1 - ycls_dev.mean()), 4)
# paired contrasts on the common stratified folds (the leaky variant uses other folds and is not paired)
def paired_cls(a, b, key):
    return paired_diff({"x": CLS[a][key].to_numpy()}, {"x": CLS[b][key].to_numpy()}, key="x")
R["cls_contrasts"] = {}
for m in ["logit", "rf"]:
    for key in ["f1", "recall", "precision", "pr_auc", "brier"]:
        R["cls_contrasts"][f"{m}_smote_vs_none_{key}"] = paired_cls(f"{m} | engineered | SMOTE", f"{m} | engineered | none", key)
        R["cls_contrasts"][f"{m}_thr_vs_smote_{key}"] = paired_cls(f"{m} | engineered | threshold-tuned", f"{m} | engineered | SMOTE", key)
        R["cls_contrasts"][f"{m}_eng_vs_orig_{key}"] = paired_cls(f"{m} | engineered | none", f"{m} | original | none", key)
        R["cls_contrasts"][f"{m}_cw_vs_none_{key}"] = paired_cls(f"{m} | engineered | class_weight", f"{m} | engineered | none", key)


# calibration: mean predicted probability vs. prevalence, and the prior-shift formula
pi0 = float(ycls_dev.mean()); R["prevalence_dev"] = round(pi0, 4)
R["prior_shift_odds_factor"] = round((1 - pi0) / pi0, 2)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
order = ["none", "class_weight", "SMOTE", "undersample", "LEAKY SMOTE"]
for a, model in zip(ax, ["logit", "rf"]):
    labs = []; vals = {"precision": [], "recall": [], "f1": []}
    for t in order:
        key = f"{model} | engineered | {t}"; labs.append(t)
        for k in vals: vals[k].append(cls_tab.loc[key, k])
    xx = np.arange(len(order)); w = 0.26
    for j, (k, col) in enumerate(zip(vals, ["#4C72B0", "#55A868", "#C44E52"])):
        a.bar(xx + (j - 1) * w, vals[k], w, label=k, color=col)
    a.set_xticks(xx); a.set_xticklabels(labs, fontsize=8); a.set_ylim(0, 1.05)
    a.set_title(f"{'Logistic regression' if model=='logit' else 'Random forest'}: premium-home detection by treatment")
ax[0].legend(fontsize=8, loc="lower left", framealpha=0.9); plt.tight_layout(); plt.savefig(f"{FIG}/fig_imbalance.png"); plt.show()
# reliability of predicted probabilities (none vs SMOTE, logistic regression)
fig, ax = plt.subplots(figsize=(4.6, 3.6))
for key, col in [("logit | engineered | none", "#4C72B0"), ("logit | engineered | SMOTE", "#C44E52"), ("logit | engineered | class_weight", "#55A868")]:
    pr_ = np.nanmean(CLS_PROBS[key], axis=0)   # average over repeats of the out-of-fold probability
    bins = np.quantile(pr_, np.linspace(0, 1, 9)); idx = np.clip(np.searchsorted(bins, pr_, side="right") - 1, 0, 7)
    xs = [pr_[idx == b].mean() for b in range(8)]; ys_ = [ycls_dev[idx == b].mean() for b in range(8)]
    ax.plot(xs, ys_, "o-", color=col, label=key.split(" | ")[-1])
ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set_xlabel("mean predicted probability (bin)"); ax.set_ylabel("observed share of premium homes")
ax.set_title("Reliability diagram (out-of-fold, logistic regression)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/fig_calibration.png"); plt.show()

# %% [code] holdout
# ---- Part 3: the same models on original vs. engineered features, hold-out ----
HOLD = {}
for model, mk in [("ridge", ridge_model), ("hgb", hgb_model)]:
    for label, kw in [("original", STAGES["S0 original"]), ("engineered", S4)]:
        rows = dev_keep if label == "engineered" else np.arange(len(X_dev))
        p = Pipeline([("prep", make_prep(**kw)), ("model", mk())]).fit(X_dev.iloc[rows], ylog_dev[rows])
        pred = p.predict(X_hold)
        HOLD[f"{model} | {label}"] = {"rmsle": rmsle_from_log(ylog_hold, pred), "r2_log": float(r2_score(ylog_hold, pred)),
                                      "mae_usd": float(mean_absolute_error(np.expm1(ylog_hold), np.expm1(pred))),
                                      "mape": float(np.mean(np.abs(np.expm1(pred) - np.expm1(ylog_hold)) / np.expm1(ylog_hold))),
                                      "within_10pct": float(np.mean(np.abs(np.expm1(pred) / np.expm1(ylog_hold) - 1) < 0.10)),
                                      "n_feat": int(p.named_steps["model"].n_features_in_)}
for model, mk in [("logit", logit_model), ("rf", rf_model)]:
    for label, kw in [("original", STAGES["S0 original"]), ("engineered", S4)]:
        rows = dev_keep if label == "engineered" else np.arange(len(X_dev))
        p = Pipeline([("prep", make_prep(**kw)), ("model", mk())]).fit(X_dev.iloc[rows], ycls_dev[rows])
        prob = p.predict_proba(X_hold)[:, 1]
        HOLD[f"{model} | {label}"] = clf_metrics(ycls_hold, prob)
    p = ImbPipeline(make_prep(**S4).steps + [("smote", SMOTE(k_neighbors=5, random_state=SEED)), ("model", mk())]).fit(X_dev.iloc[dev_keep], ycls_dev[dev_keep])
    HOLD[f"{model} | engineered+SMOTE"] = clf_metrics(ycls_hold, p.predict_proba(X_hold)[:, 1])
hold_reg = pd.DataFrame({k: v for k, v in HOLD.items() if k.split(" | ")[0] in ("ridge", "hgb")}).T
hold_cls = pd.DataFrame({k: v for k, v in HOLD.items() if k.split(" | ")[0] in ("logit", "rf")}).T
R["holdout"] = {k: {kk: (round(float(vv), 5) if isinstance(vv, (float, int, np.floating)) else vv) for kk, vv in v.items()} for k, v in HOLD.items()}
# residual diagnostics for the engineered ridge model on the hold-out set
p = Pipeline([("prep", make_prep(**S4)), ("model", ridge_model())]).fit(X_dev.iloc[dev_keep], ylog_dev[dev_keep])
res = ylog_hold - p.predict(X_hold)
R["holdout_ridge_resid_sd"] = round(float(res.std()), 4)
R["holdout_ridge_resid_shapiro_p"] = round(float(stats.shapiro(res)[1]), 4)
jw = int(np.argmax(np.abs(res)))
R["holdout_ridge_worst_id"] = int(raw["Id"].iloc[idx_hold[jw]])
R["holdout_ridge_worst_resid"] = round(float(res[jw]), 3)
R["holdout_ridge_worst_condition"] = str(X_hold["SaleCondition"].iloc[jw])
R["holdout_ridge_worst_price"] = float(np.expm1(ylog_hold[jw])); R["holdout_ridge_worst_pred"] = float(np.expm1(p.predict(X_hold)[jw]))
R["holdout_resid_within_2sd"] = round(float(np.mean(np.abs(res) < 2 * res.std())), 4)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
ax[0].scatter(np.expm1(p.predict(X_hold)) / 1000, np.expm1(ylog_hold) / 1000, s=8, alpha=0.6)
lim = [0, max(np.expm1(ylog_hold)) / 1000 * 1.05]; ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlabel("predicted price (thousand USD)"); ax[0].set_ylabel("actual price (thousand USD)"); ax[0].set_title("Hold-out predictions, ridge on engineered features")
ax[1].hist(res, bins=30, color="#4C72B0"); ax[1].set_title("Hold-out residuals (log scale)"); ax[1].set_xlabel("log(actual) - log(predicted)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig_holdout.png"); plt.show()

# %% [code] lit_figure
# ---- Part 5: visual comparison with Truong et al. (2020) -------------------
# Left: their Table 2 (train/test RMSLE on the Beijing data, p. 440) next to this
# report's cross-validated and hold-out RMSLE on the Ames data.  Right: their
# cumulative-explained-variance statement ("almost converges at the 30th
# component", p. 436) next to the Ames curve of Figure 7.
truong = {"Random forest": (0.12980, 0.16568), "XGBoost": (0.16118, 0.16603), "LightGBM": (0.16687, 0.16944),
          "Hybrid": (0.14969, 0.16372), "Stacked": (0.16404, 0.16350)}
ours = {"Ridge (S5)": (summarize(RES["ridge | S5 +outlier removal"])[0], HOLD["ridge | engineered"]["rmsle"]),
        "Boosting (S5)": (summarize(RES["hgb | S5 +outlier removal"])[0], HOLD["hgb | engineered"]["rmsle"])}
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
labels = list(truong) + list(ours); x = np.arange(len(labels)); w = 0.38
tr_vals = [truong[k][0] for k in truong] + [ours[k][0] for k in ours]
te_vals = [truong[k][1] for k in truong] + [ours[k][1] for k in ours]
ax[0].bar(x - w / 2, tr_vals, w, color=["#C9C9C9"] * 5 + ["#9DB7D6"] * 2, label="train (Truong) / CV (this report)")
ax[0].bar(x + w / 2, te_vals, w, color=["#7F7F7F"] * 5 + ["#4C72B0"] * 2, label="test split (Truong) / hold-out (this report)")
ax[0].axhline(0.11260, color="k", ls=":", lw=1); ax[0].text(0.05, 0.1135, "Kaggle benchmark cited by Truong et al. (0.1126)", fontsize=7)
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=8, rotation=15); ax[0].set_ylabel("RMSLE"); ax[0].set_ylim(0.10, 0.175)
ax[0].set_title("Truong et al. (2020), Table 2, Beijing data (grey) vs. this report, Ames data (blue)", fontsize=9); ax[0].legend(fontsize=7, loc="upper right")
ax[0].axvline(4.5, color="grey", lw=0.8); ax[0].text(4.6, 0.168, "different data sets:\nnot directly comparable", fontsize=7, color="grey")
ax[1].plot(np.arange(1, len(cum) + 1), cum, color="#4C72B0", label="Ames engineered matrix (this report)")
ax[1].axvline(30, color="#7F7F7F", ls="--", lw=1); ax[1].text(32, 0.45, "Truong et al.: variance\n'almost converges at the\n30th component' (58 columns)", fontsize=7, color="#555555")
ax[1].axhline(cum[29], color="#4C72B0", ls=":", lw=0.8); ax[1].text(120, cum[29] - 0.06, f"Ames: {cum[29]:.0%} at 30 components", fontsize=7, color="#4C72B0")
ax[1].set_xlabel("number of principal components"); ax[1].set_ylabel("cumulative explained variance"); ax[1].set_title("PCA variance: their statement vs. this matrix", fontsize=9)
plt.tight_layout(); plt.savefig(f"{FIG}/fig_literature.png"); plt.show()
R["cum_var_at_30"] = round(float(cum[29]), 4)
R["truong_rf_gap"] = round(0.16568 - 0.12980, 5)

# %% [code] save
# ---- Persist every reported number -----------------------------------------
R["all_configs"] = {k: {"rmsle_mean": summarize(v)[0], "rmsle_sd": summarize(v)[1], "mae_usd": float(np.mean(v["mae_usd"])),
                        "rmsle_regular": float(np.mean(v["rmsle_regular"])), "rmsle_folds": [float(x) for x in v["rmsle"]],
                        "rmsle_regular_folds": [float(x) for x in v["rmsle_regular"]],
                        "r2": float(np.mean(v["r2"])), "n_feat": int(np.median(v["n_feat"])), "fit_s": float(np.mean(v["fit_s"]))}
                    for k, v in RES.items()}
R["versions"] = {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "pandas": pd.__version__,
                 "numpy": np.__version__, "imblearn": imblearn.__version__}
json.dump(R, open("results.json", "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
print(f"Results saved to results.json ({len(RES)} regression and {len(CLS)} classification configurations evaluated).")
