"""CRISP-DM phase 2, Data Understanding: descriptive facts about the data file and checks of its quality.

eda()          size, types, missing values, the distribution of price, the four houses above 4,000 sq ft, sales by
               year, and the correlations that shaped the feature engineering
data_facts()   which columns have missing entries, and in which of them the missing code means "feature absent"
quality()      checks of identity, ranges, and internal consistency; each returns the number of rows that fail
dictionary()   one line per column of the file: what it is, its type, and how the feature ladder treats it

Every function returns plain Python data for the metrics file.
"""
import numpy as np
from scipy import stats

from .config import OUTLIER_SQFT
from .preparation import ORDINAL_MAPS, STRUCTURAL_NA

# What each column of the file is, in this project's own words (the official documentation is the data dictionary of
# De Cock, 2011, and the description file on the competition page)
COLUMNS = {
    "Id": "Row identifier", "MSSubClass": "Building class, a numeric code for the type of dwelling", "MSZoning": "Zoning class of the property",
    "LotFrontage": "Length of street bordering the lot (feet)", "LotArea": "Area of the lot (sq ft)", "Street": "Surface of the access road",
    "Alley": "Surface of the alley access, if any", "LotShape": "Regularity of the lot's shape", "LandContour": "How level the lot is",
    "Utilities": "Utilities connected to the property", "LotConfig": "Position of the lot (inside, corner, cul-de-sac)", "LandSlope": "Slope of the lot",
    "Neighborhood": "Neighborhood within the city of Ames", "Condition1": "Nearness to a main road, a railroad, or a park",
    "Condition2": "A second such condition, if present", "BldgType": "Kind of building (single-family, duplex, townhouse)",
    "HouseStyle": "Number of stories and style", "OverallQual": "Rating of materials and finish, 1 to 10", "OverallCond": "Rating of overall condition, 1 to 10",
    "YearBuilt": "Year of construction", "YearRemodAdd": "Year of the last remodeling or addition (year built if none)", "RoofStyle": "Shape of the roof",
    "RoofMatl": "Roofing material", "Exterior1st": "Main exterior covering", "Exterior2nd": "Second exterior covering, if any",
    "MasVnrType": "Kind of masonry veneer", "MasVnrArea": "Area of masonry veneer (sq ft)", "ExterQual": "Quality of the exterior material",
    "ExterCond": "Present condition of the exterior", "Foundation": "Kind of foundation", "BsmtQual": "Height of the basement, as a quality rating",
    "BsmtCond": "Condition of the basement", "BsmtExposure": "Walkout or garden-level exposure of the basement",
    "BsmtFinType1": "Rating of the first finished basement area", "BsmtFinSF1": "Size of the first finished basement area (sq ft)",
    "BsmtFinType2": "Rating of a second finished basement area", "BsmtFinSF2": "Size of the second finished basement area (sq ft)",
    "BsmtUnfSF": "Unfinished basement area (sq ft)", "TotalBsmtSF": "Total basement area (sq ft)", "Heating": "Kind of heating",
    "HeatingQC": "Quality and condition of the heating", "CentralAir": "Central air conditioning (yes or no)", "Electrical": "Electrical system",
    "1stFlrSF": "First-floor area (sq ft)", "2ndFlrSF": "Second-floor area (sq ft)", "LowQualFinSF": "Finished area of low quality, all floors (sq ft)",
    "GrLivArea": "Living area above ground (sq ft)", "BsmtFullBath": "Full bathrooms in the basement", "BsmtHalfBath": "Half bathrooms in the basement",
    "FullBath": "Full bathrooms above ground", "HalfBath": "Half bathrooms above ground", "BedroomAbvGr": "Bedrooms above ground",
    "KitchenAbvGr": "Kitchens above ground", "KitchenQual": "Quality of the kitchen", "TotRmsAbvGrd": "Rooms above ground, not counting bathrooms",
    "Functional": "Functionality rating (typical to severely damaged)", "Fireplaces": "Number of fireplaces", "FireplaceQu": "Quality of the fireplace",
    "GarageType": "Location of the garage", "GarageYrBlt": "Year the garage was built", "GarageFinish": "Interior finish of the garage",
    "GarageCars": "Capacity of the garage in cars", "GarageArea": "Area of the garage (sq ft)", "GarageQual": "Quality of the garage",
    "GarageCond": "Condition of the garage", "PavedDrive": "Paving of the driveway", "WoodDeckSF": "Area of wood deck (sq ft)",
    "OpenPorchSF": "Area of open porch (sq ft)", "EnclosedPorch": "Area of enclosed porch (sq ft)", "3SsnPorch": "Area of three-season porch (sq ft)",
    "ScreenPorch": "Area of screened porch (sq ft)", "PoolArea": "Area of the pool (sq ft)", "PoolQC": "Quality of the pool", "Fence": "Quality of the fence",
    "MiscFeature": "Other feature (shed, second garage, tennis court, and so on)", "MiscVal": "Dollar value of the other feature",
    "MoSold": "Month of sale", "YrSold": "Year of sale", "SaleType": "Kind of sale contract (warranty deed, new construction, and so on)",
    "SaleCondition": "Condition of sale (normal, abnormal, partial, family, and so on)", "SalePrice": "Sale price in dollars (the target)",
}


def eda(raw, X, y_price):
    num = X.select_dtypes(include="number").columns.tolist()
    na = X.isna().sum(); na = na[na > 0]
    giant = raw[raw["GrLivArea"] > OUTLIER_SQFT]
    size_cols = ["GrLivArea", "1stFlrSF", "2ndFlrSF", "TotalBsmtSF", "GarageArea", "TotRmsAbvGrd"]
    corr = X[size_cols].assign(TotalSF=X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]).corr()
    return {"n": int(len(X)), "p": int(X.shape[1]), "n_numeric": len(num), "n_categorical": int(X.shape[1] - len(num)),
            "n_cols_with_na": int(len(na)), "na_cell_share": float(X.isna().sum().sum() / X.size),
            "price_median": float(y_price.median()), "price_mean": float(y_price.mean()), "price_min": float(y_price.min()), "price_max": float(y_price.max()),
            "price_skew": float(stats.skew(y_price)), "logprice_skew": float(stats.skew(np.log1p(y_price))),
            "giant": [{"Id": int(r.Id), "GrLivArea": int(r.GrLivArea), "SalePrice": int(r.SalePrice), "SaleCondition": str(r.SaleCondition)} for r in giant.itertuples()],
            "n_giant": int(len(giant)), "n_giant_partial": int((giant["SaleCondition"] == "Partial").sum()),
            "sales_by_year": {int(k): int(v) for k, v in X["YrSold"].value_counts().sort_index().items()},
            "median_price_by_year": {int(k): float(v) for k, v in y_price.groupby(X["YrSold"]).median().items()},
            "mean_logprice_by_year": {int(k): float(v) for k, v in np.log1p(y_price).groupby(X["YrSold"]).mean().items()},
            "n_not_normal": int((X["SaleCondition"] != "Normal").sum()), "share_not_normal": float((X["SaleCondition"] != "Normal").mean()),
            "n_pre1940": int((X["YearBuilt"] < 1940).sum()), "share_pre1940": float((X["YearBuilt"] < 1940).mean()),
            "n_neighborhoods": int(X["Neighborhood"].nunique()),
            "corr_quality_logprice": float(np.corrcoef(X["OverallQual"], np.log1p(y_price))[0, 1]),
            "corr_grliv_logprice": float(np.corrcoef(X["GrLivArea"], np.log1p(y_price))[0, 1]),
            "size_corr_names": list(corr.columns), "size_corr": corr.round(4).values.tolist(),
            "corr_totalsf_grliv": float(corr.loc["TotalSF", "GrLivArea"]), "corr_1st_bsmt": float(corr.loc["1stFlrSF", "TotalBsmtSF"])}


def data_facts(X):
    """Columns with missing entries, and those in which the missing code means that the house lacks the feature."""
    with_na = [c for c in X.columns if X[c].isna().any()]
    # GarageYrBlt is missing exactly for the houses without a garage (checked below), so its NA is structural as well
    no_garage = X["GarageType"].isna()
    assert (X["GarageYrBlt"].isna() == no_garage).all()
    structural = [c for c in with_na if c in STRUCTURAL_NA or c == "GarageYrBlt"]
    return {"n_rows": int(len(X)), "columns_with_missing": with_na, "n_columns_with_missing": len(with_na),
            "structural_missing": structural, "n_structural_missing": len(structural),
            "other_missing": {c: int(X[c].isna().sum()) for c in with_na if c not in structural},
            "n_sale_years": {str(k): int(v) for k, v in X["YrSold"].value_counts().sort_index().items()}}


def quality(raw, X, y_price):
    """Data-quality checks. Each entry gives the number of rows that fail the check and what the project does about it."""
    bsmt = ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]
    garage = ["GarageType", "GarageYrBlt", "GarageFinish", "GarageQual", "GarageCond"]
    has_bsmt, has_garage = X["TotalBsmtSF"] > 0, X["GarageArea"] > 0
    top_share = {c: float(X[c].value_counts(normalize=True, dropna=False).iloc[0]) for c in X.columns}
    checks = [
        ("Id is unique", int(raw["Id"].duplicated().sum()), "none needed"),
        ("No two houses have identical predictors and price", int(raw.drop(columns=["Id"]).duplicated().sum()), "none needed"),
        ("Sale price is positive", int((y_price <= 0).sum()), "none needed"),
        ("Month of sale is 1 to 12 and year of sale is 2006 to 2010", int((~X["MoSold"].between(1, 12) | ~X["YrSold"].between(2006, 2010)).sum()), "none needed"),
        ("Year built is not after the year of sale", int((X["YearBuilt"] > X["YrSold"]).sum()), "ages are floored at zero"),
        ("Year of remodeling is not before the year built", int((X["YearRemodAdd"] < X["YearBuilt"]).sum()), "none needed"),
        ("Year of remodeling is not after the year of sale", int((X["YearRemodAdd"] > X["YrSold"]).sum()), "ages are floored at zero"),
        ("Garage year is not after the year of sale", int((X["GarageYrBlt"] > X["YrSold"]).sum()), "ages are floored at zero"),
        ("Living area equals first floor + second floor + low-quality finished area", int((X["GrLivArea"] != X["1stFlrSF"] + X["2ndFlrSF"] + X["LowQualFinSF"]).sum()), "none needed"),
        ("Basement area equals finished type 1 + finished type 2 + unfinished", int((X["TotalBsmtSF"] != X["BsmtFinSF1"] + X["BsmtFinSF2"] + X["BsmtUnfSF"]).sum()), "none needed"),
        ("A house with a basement has all five basement descriptors", int((has_bsmt & X[bsmt].isna().any(axis=1)).sum()), "a missing descriptor is coded as absent (level None)"),
        ("A house without a basement has no basement descriptor", int((~has_bsmt & X[bsmt].notna().any(axis=1)).sum()), "none needed"),
        ("A house with a garage has all five garage descriptors", int((has_garage & X[garage].isna().any(axis=1)).sum()), "none needed"),
        ("A house without a garage has no garage descriptor", int((~has_garage & X[garage].notna().any(axis=1)).sum()), "none needed"),
        ("Fireplace quality is recorded exactly when there is a fireplace", int(((X["Fireplaces"] > 0) != X["FireplaceQu"].notna()).sum()), "none needed"),
        ("Pool quality is recorded exactly when there is a pool", int(((X["PoolArea"] > 0) != X["PoolQC"].notna()).sum()), "none needed"),
        ("Veneer type and veneer area are missing together", int((X["MasVnrType"].isna() != X["MasVnrArea"].isna()).sum()), "type becomes None and area 0"),
        ("Veneer area is zero when the veneer type is None", int(((X["MasVnrType"] == "None") & (X["MasVnrArea"] > 0)).sum()), "left as recorded"),
        ("Living area is at or below 4,000 sq ft", int((X["GrLivArea"] > OUTLIER_SQFT).sum()), "removed from training rows at the last rung (S5), never from test rows"),
    ]
    near_constant = sorted((c for c, v in top_share.items() if v >= 0.99), key=lambda c: -top_share[c])
    return {"checks": [{"check": c, "rows_failing": n, "handling": h} for c, n, h in checks],
            "n_checks": len(checks), "n_checks_with_failures": int(sum(n > 0 for _, n, _ in checks)),
            "near_constant_columns": {c: top_share[c] for c in near_constant},
            "n_numeric_abs_skew_above_0.75": int((X.select_dtypes(include="number").skew().abs() > 0.75).sum())}


def dictionary(raw):
    """One line per column of the data file: role, type, description, missing entries, distinct values, treatment."""
    rows = []
    for c in raw.columns:
        numeric = raw[c].dtype.kind in "if"
        if c == "Id":
            role, treatment = "identifier", "not used"
        elif c == "SalePrice":
            role, treatment = "target", "modeled as log(1 + price)"
        else:
            role = "predictor"
            treatment = ("categorical from S1 on (a code, not a quantity)" if c == "MSSubClass" else
                         "integer code from S2 on (ordered scale)" if c in ORDINAL_MAPS else "numeric" if numeric else "one-hot encoded")
        rows.append({"column": c, "role": role, "type_in_file": "numeric" if numeric else "categorical", "description": COLUMNS[c],
                     "missing": int(raw[c].isna().sum()), "distinct_values": int(raw[c].nunique()),
                     "missing_means": ("the house lacks the feature" if c in STRUCTURAL_NA or c == "GarageYrBlt" else "unknown value") if raw[c].isna().any() else "",
                     "treatment_in_the_ladder": treatment})
    return rows
