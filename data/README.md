# Data

Three kinds of data live here: the raw file of house sales, the processed files that the pipeline writes from it, and
the audit of published studies that motivated the design.

```
data/
├── raw/train.csv                    the data file of the study (read-only input)
├── data_dictionary.csv              one line per column: description, type, missing entries, treatment
├── processed/                       written by scripts/03_data_preparation.py and scripts/06_deployment.py
│   ├── split_assignments.csv        every house: development or hold-out, and its test fold in each repetition
│   ├── features_engineered.csv      all houses after cleaning, ordinal coding, and feature creation (99 predictors)
│   ├── model_matrix.csv             the numeric matrix of the final model (254 columns: scaled and one-hot encoded)
│   └── example_new_houses.csv       five hold-out houses without their prices, as input for scripts/predict.py
└── literature_audit/                how 17 published studies of these data evaluate their models
```

## Raw data: `raw/train.csv`

| Item | Description |
|---|---|
| Content | 1,460 sales of residential property in Ames, Iowa, from 2006 through 2010 |
| Columns | 81: `Id`, 79 predictors (36 numeric and 43 categorical), and `SalePrice` (median $163,000) |
| Source | Training file of the Kaggle competition *House Prices: Advanced Regression Techniques* (Montoya & DataCanary, 2016), <https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data> |
| Origin | A subset of the 2,930 sales that De Cock (2011) compiled from the records of the Ames City Assessor's Office |
| Size | 460,676 bytes |
| SHA-256 | `1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41` |

**Integrity.** `scripts/ames/data.py` computes the SHA-256 hash of the file before anything runs and stops if it is
not the value above, so a different version of the file cannot be used by mistake.

**Missing values.** Only `NA` and the empty string are read as missing. The default settings of pandas would also
read the legitimate level `None` of `MasVnrType` (864 houses) as missing. Of the 19 columns with missing entries, 15
use `NA` to say that the house lacks the feature (no garage, no basement, no pool); `data_dictionary.csv` marks them.

**Terms of use.** The file is included because the course project requires a repository that contains its data. I
found no license statement for it at either source, so the MIT license of this repository covers the code only; the
data remain the property of their owners and are provided here for educational use with attribution (see References
in the main README). To use your own copy instead, download `train.csv` from the competition page (a Kaggle account
and acceptance of the competition rules are required), put it in `data/raw/`, or name its location in the
environment variable `AMES_DATA`. The hash check confirms that it is the same file.

## Processed data: `processed/`

The processed files are a **record, not an input**: no script reads them back. Preparation in this project is part
of the model. Every step that learns from data (medians, category lists, skewness tests, scaling constants) sits in
one scikit-learn pipeline and is learned again from the training rows of every split, because fitting it once on all
rows would leak information from the test rows into the model. The files show what the final model sees, with the
preparation fitted on the 1,164 development houses at or below 4,000 sq ft (column `used_to_fit_preparation`).

| File | Rows | Content |
|---|---|---|
| `split_assignments.csv` | 1,460 | `set` (development: 1,168; hold-out: 292), the test fold of each development house in the two repetitions of 5-fold cross-validation, and a mark for the four houses above 4,000 sq ft |
| `features_engineered.csv` | 1,460 | readable features after rungs S1 to S3: the 79 predictors cleaned and ordinal-coded, plus 20 created features |
| `model_matrix.csv` | 1,460 | the 254 columns that enter the ridge regression after rungs S4 and S5: 75 numeric columns (log-transformed where skewed, then scaled) and 179 one-hot columns |
| `example_new_houses.csv` | 5 | raw columns of five hold-out houses without `SalePrice` |

The split and the folds follow from the data file and the seed (7255); `outputs/metrics/03_data_preparation.json`
stores the SHA-256 hash of each processed file, so a rerun can be compared.

## Literature audit: `literature_audit/`

A structured search (OpenAlex and Crossref, studies from 2019 on) for published studies that fit a predictive model
of sale price to the Ames data, and a table of how each of the 17 studies read in full evaluated its models. It is
the evidence for the problem that phase 1 (Business Understanding) states.

| File | Content |
|---|---|
| `search_protocol.md` | the question, the sources, the exact queries, and the rules for screening and coding |
| `search_records.json` | the 149 unique records that the searches returned |
| `screening.csv` | the decision for every record at the title stage, with its reason |
| `retrieval_order.json` | the random order (seed 7255) in which the 45 remaining records were retrieved; the protocol says why 27 of them could not be read |
| `audit.csv` | one row per included study: data, validation design, where preprocessing was fitted, uncertainty reported, tests beyond a random split, code link, metrics |
| `search_summary.json` | the counts that the project quotes |

The table was coded by one reader from the full text of each study. A correction is welcome as an issue on the
repository.
