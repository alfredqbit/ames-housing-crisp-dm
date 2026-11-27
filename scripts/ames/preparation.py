"""Feature engineering for the Ames housing data: the transformers of the Assignment 3 pipeline.

Every class below is copied without change from the archived original study (scripts/legacy/a3_pipeline.py, cell
"transformers"); only the imports and this docstring were added, and the one transformer that this project does not
use (a permutation-importance selector) was left out. The two tables at the end of the file (CREATED_DEFINITIONS and
STAGE_ADDS) describe the created columns and the rungs in words. Each transformer learns what it needs (medians, modes,
neighborhood medians, skewness, one-hot vocabularies, scaling constants) in fit(), so that inside a pipeline it is
fitted on the training rows of the split at hand and never on evaluation rows.

Stage switches of make_prep():
    S0 original            domain=False, ordinal=False, create=False, skew=False, scaler=None
    S1 + domain imputation domain=True
    S2 + ordinal encoding  ordinal=True
    S3 + feature creation  create=True      (20 created columns, see FeatureCreator)
    S4 + log-skew, scaling skew=True, scaler="standard"
    S5 + outlier removal   same transformer as S4; houses above 4,000 sq ft are dropped from TRAINING rows only
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler, TargetEncoder

from .config import SEED, FAST

# Columns whose NA means "feature absent" according to the data dictionary
STRUCTURAL_NA = ["Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
                 "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
                 "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature"]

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


STAGES = {
    "S0 original":            dict(domain=False, ordinal=False, create=False, skew=False, scaler=None),
    "S1 +domain imputation":  dict(domain=True,  ordinal=False, create=False, skew=False, scaler=None),
    "S2 +ordinal encoding":   dict(domain=True,  ordinal=True,  create=False, skew=False, scaler=None),
    "S3 +feature creation":   dict(domain=True,  ordinal=True,  create=True,  skew=False, scaler=None),
    "S4 +log-skew & scaling": dict(domain=True,  ordinal=True,  create=True,  skew=True,  scaler="standard"),
    "S5 +outlier removal":    dict(domain=True,  ordinal=True,  create=True,  skew=True,  scaler="standard"),
}
DROP = {s: s.startswith("S5") for s in STAGES}      # S5 drops the > 4,000 sq ft houses from training rows only
ENGINEERED = STAGES["S5 +outlier removal"]
ORIGINAL = STAGES["S0 original"]


def pipeline_for(stage_kw, model):
    """Preprocessing for one stage followed by a learner."""
    return Pipeline([("prep", make_prep(**stage_kw)), ("model", model)])


# What each created column is, in words (the code is FeatureCreator.transform above; tests/ checks that the two lists agree)
CREATED_DEFINITIONS = {
    "TotalSF": "TotalBsmtSF + 1stFlrSF + 2ndFlrSF",
    "TotalBath": "FullBath + 0.5 x HalfBath + BsmtFullBath + 0.5 x BsmtHalfBath",
    "TotalPorchSF": "OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch + WoodDeckSF",
    "HouseAge": "YrSold - YearBuilt, floored at 0",
    "RemodAge": "YrSold - YearRemodAdd, floored at 0",
    "GarageAge": "YrSold - GarageYrBlt, floored at 0 (garage year = year built when there is no garage)",
    "QualxSF": "OverallQual x TotalSF",
    "QualxAge": "OverallQual x HouseAge",
    "GrLivArea_sq": "GrLivArea squared",
    "OverallQual_sq": "OverallQual squared",
    "HasPool": "1 if PoolArea > 0",
    "HasGarage": "1 if GarageArea > 0",
    "HasBsmt": "1 if TotalBsmtSF > 0",
    "HasFireplace": "1 if Fireplaces > 0",
    "Has2ndFlr": "1 if 2ndFlrSF > 0",
    "Remodeled": "1 if YearRemodAdd differs from YearBuilt",
    "IsNew": "1 if YrSold equals YearBuilt",
    "MoSold_sin": "sin(2 pi MoSold / 12)",
    "MoSold_cos": "cos(2 pi MoSold / 12)",
    "RoomsPerArea": "1000 x TotRmsAbvGrd / GrLivArea",
}
STAGE_ADDS = {
    "S0 original": "the 79 original predictors; numeric NA becomes the median, categorical NA its own level; one-hot encoding",
    "S1 +domain imputation": "rules from the data dictionary: NA becomes None or 0 where it means the feature is absent; garage year becomes "
                             "year built; veneer area 0; electrical system the mode; lot frontage the median; building class categorical",
    "S2 +ordinal encoding": "ordered categorical columns as integers (excellent = 5 to poor = 1, absent = 0, and similar scales)",
    "S3 +feature creation": "20 created columns: totals, ages, indicators, products and squares, month as sine and cosine",
    "S4 +log-skew & scaling": "log(1 + x) for nonnegative numeric columns with absolute skewness above 0.75 in the training rows, then z scores",
    "S5 +outlier removal": "houses above 4,000 sq ft removed from the training rows; test rows are never removed",
}
