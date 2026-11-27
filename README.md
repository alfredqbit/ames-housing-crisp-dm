# Feature Engineering on the Ames Housing Data: A Reproducible CRISP-DM Project

**What a documented sequence of engineered features adds to two models of house prices, and how far that estimate
can be trusted.**

Project 1, *Implement Best Practices for Reproducible Research in Data Science* · DDS7255: Advanced Research Design in
Data Science · School of Technology and Engineering, National University · Alfredo Sepúlveda-Jiménez · November 2026

One command reruns every number, table, and figure of the project; a second command compares the rerun with the
stored reference values, value by value.

```bash
pip install -r requirements.txt
python scripts/run_all.py
```

## Project Overview

Models of house prices are used by tax assessors, mortgage underwriters, and valuation firms (Mayer et al., 2019),
for whom an error of a few percent is thousands of dollars on one house. Studies of the Ames housing data often report that feature
engineering improves such models, but most support the claim with one random split scored once. That design cannot
show whether a gain is larger than the variation between one split and the next, which step produced it, or whether
it holds on the houses that a model will meet in use. A structured search for this project found 17 published studies
that fit a model of sale price to these data and could be read in full: nine used a single split, twelve reported no
measure of uncertainty for their comparisons, and none tested later sales (`data/literature_audit/`).

This project estimates what a documented ladder of six feature-engineering rungs contributes to two models of sale
price, ridge regression and gradient boosting, with every step fitted inside the resampling. It asks three questions.
**RQ1:** how much does each step change the cross-validated error, and which changes exceed resampling variation?
**RQ2:** can recursive feature elimination shrink the engineered feature set without loss, and how stable is the
selected set? **RQ3:** do the answers replicate when the archived code is rerun, reproduce on 100 new partitions of
the data, and generalize to later years, unseen neighborhoods, and other kinds of sale?

The short answer is an estimate with its limits. The engineered features lower the error of ridge regression by
about a tenth and change nothing detectable for gradient boosting. Nearly half of the gain comes from one rule that
removes four very large houses from the training rows, and the credit for creating features depends on the order in
which the steps are added. Feature selection keeps about a quarter of the columns at a small, consistent cost. The
directions of these findings hold on new partitions, while single hold-out numbers do not, and the error is about a
tenth higher on later years and on unseen neighborhoods. The numbers are under
[Results and Insights](#results-and-insights).

The repository follows the six phases of CRISP-DM, the Cross-Industry Standard Process for Data Mining (Wirth & Hipp,
2000). Each phase is one script in `scripts/` and one notebook in `notebooks/`; the phases exchange files, not
variables, so any phase can be rerun alone. The analysis is that of my paper for Signature Assignment 8 of the same
course. This repository reorganizes its code into CRISP-DM modules, adds the deployment phase, and keeps the values
reported in the paper as a reference against which every rerun is checked.

## Dataset Information

| Item | Description |
|---|---|
| **Data** | Sales of residential property in Ames, Iowa, 2006 through 2010 |
| **File** | [`data/raw/train.csv`](data/raw/train.csv) (460,676 bytes) |
| **Source** | Training file of the Kaggle competition *House Prices: Advanced Regression Techniques* (Montoya & DataCanary, 2016), <https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data> |
| **Origin** | A subset of the 2,930 sales that De Cock (2011) compiled from the records of the Ames City Assessor's Office |
| **Unit and size** | One row per sale: 1,460 rows and 81 columns |
| **Predictors** | 79: 36 numeric and 43 categorical (size, quality, age, location, and condition of the house and the lot; kind of sale) |
| **Target** | `SalePrice` in dollars (median $163,000); the models predict log(1 + price) |
| **Missing values** | 19 predictors have missing entries; in 15 of them `NA` means that the house lacks the feature (no garage, no basement, no pool) |
| **Integrity** | SHA-256 `1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41`, checked by the code before every run |

[`data/data_dictionary.csv`](data/data_dictionary.csv) describes every column: what it is, its type, its missing
entries, and how the feature ladder treats it. [`data/README.md`](data/README.md) documents every data file, the
reading rules, and the terms of use. The processed data are in `data/processed/`: the assignment of every house to
the development or the hold-out set and to its folds, the engineered features in readable form, and the numeric
matrix that enters the final model.

The file is included because the project requires a repository that contains its data. I found no license statement
for it at either source, so the MIT license of this repository covers the code only; the data remain the property of
their owners and are provided for educational use with attribution.

A second, small data set is the audit of published studies in `data/literature_audit/`: the search protocol, the
149 records found, the screening decision for each, and the coded table of the 17 studies.

## CRISP-DM Process

```mermaid
flowchart LR
    A["1 Business<br>Understanding"] --> B["2 Data<br>Understanding"] --> C["3 Data<br>Preparation"] --> D["4 Modeling"] --> E["5 Evaluation"] --> F["6 Deployment"]
    B -.-> A
    D -.-> C
    E -. "criteria of phase 1" .-> A
```

| Phase | What it does in this project | Script, library modules, notebook |
|---|---|---|
| **1 Business Understanding** | States the problem, the objective, three research questions, eight success criteria, the risks with their controls, and the evaluation protocol; summarizes how 17 published studies evaluated their models. Takes seconds. | `scripts/01_business_understanding.py`<br>`scripts/ames/business.py`, `config.py`<br>`notebooks/01_business_understanding.ipynb` |
| **2 Data Understanding** | Verifies the file; describes size, types, missing values and their meaning, the distribution of price, sales by year, and the four houses above 4,000 sq ft; runs 19 quality checks; writes the data dictionary. Takes seconds. | `scripts/02_data_understanding.py`<br>`scripts/ames/understanding.py`, `data.py`<br>`notebooks/02_data_understanding.ipynb` |
| **3 Data Preparation** | Fixes the development set (1,168 houses), the hold-out set (292), and 10 folds; defines the feature ladder S0 to S5 as pipeline transformers; writes the processed data. Takes seconds. | `scripts/03_data_preparation.py`<br>`scripts/ames/preparation.py`, `data.py`<br>`notebooks/03_data_preparation.ipynb` |
| **4 Modeling** | Cross-validates ridge regression and gradient boosting on every rung (RQ1); credits each step in every order of entry (all 32 combinations of the five steps); scores boosting at 12 settings; nests recursive feature elimination in the folds (RQ2). Takes about 11 minutes. | `scripts/04_modeling.py`<br>`scripts/ames/modeling.py`, `metrics.py`, `selection.py`<br>`notebooks/04_modeling.ipynb` |
| **5 Evaluation** | Scores the hold-out set once; measures what leakage would have reported; shuffles prices as a negative control; examines coefficients and importance under correlation; tests replication, 100 new partitions, later years, unseen neighborhoods, and kinds of sale (RQ3); applies the success criteria of phase 1. Takes about 23 minutes. | `scripts/05_evaluation.py`<br>`scripts/ames/evaluation.py`, `report.py`, `figures.py`<br>`notebooks/05_evaluation.ipynb` |
| **6 Deployment** | Saves the fitted model with its metadata; checks inputs and flags houses outside what was evaluated; attaches an error band to each prediction and tests it on the hold-out set; writes a model card with a monitoring plan; provides a command-line scorer. Takes seconds. | `scripts/06_deployment.py`, `predict.py`<br>`scripts/ames/deployment.py`, `report.py`<br>`notebooks/06_deployment.ipynb` |

**How the phases connect.** Each phase script is a separate process. It reads the data file and what earlier phases
wrote, and it writes its numbers to `outputs/metrics/NN_<phase>.json`, its tables to `outputs/tables/`, and its
figures to `outputs/figures/`. Phase 4 also hands its per-fold predictions to phase 5 through `outputs/cache/`, which
is not versioned. The split and the folds are never stored as state: they follow from the data file and the seed, so
every phase rebuilds them identically. Phase 5 merges the phase files into `outputs/metrics/results.json`, the single
file that holds every number of the project.

**Preparation is part of the model.** Every preparation step that learns from data (a median, a list of categories,
a skewness test, a scaling constant) is a transformer inside one scikit-learn pipeline and is learned again from the
training rows of every split. Fitting it once on all rows would leak information from the test rows, a common cause
of results that do not reproduce (Kapoor & Narayanan, 2023). The files in
`data/processed/` are therefore a record, and no script reads them back. Notebook 3 shows how much the learned values
differ between folds, and phase 5 measures what a leak would have reported.

**The cycle closes.** Phase 1 writes down what will count as a gain, as a selection without loss, and as a replicated
result. Phase 5 applies those rules to the results
([`outputs/tables/05_success_criteria_assessment.csv`](outputs/tables/05_success_criteria_assessment.csv)) and decides
which model goes to deployment and with which limits attached.

![Design of the evaluation](outputs/figures/fig2_flow.png)

*Figure 2. Design of the evaluation and the research question that each stage answers. Every feature-engineering step
and the selection are fitted on training rows only; the hold-out set is scored and never used for fitting or
selection.*

## Repository Structure

```
ames-housing-crisp-dm/
├── README.md                          this file
├── requirements.txt                   pinned versions of every package that the project imports
├── requirements-lock.txt              the complete environment of the reference run (pip freeze)
├── LICENSE                            MIT license (covers the code)
├── CITATION.cff                       how to cite the repository
├── .gitignore, .gitattributes         what Git leaves out; data files are kept byte for byte on every system
│
├── data/                              raw and processed datasets
│   ├── README.md                      source, terms of use, and description of every data file
│   ├── data_dictionary.csv            one line per column of the raw file
│   ├── raw/train.csv                  the data file: 1,460 sales (hash-checked on every load)
│   ├── processed/                     split assignments, engineered features, model matrix, example input
│   └── literature_audit/              how 17 published studies evaluated their models
│
├── scripts/                           Python scripts for data processing, modeling, evaluation, and deployment
│   ├── 01_business_understanding.py   CRISP-DM phase 1
│   ├── 02_data_understanding.py       CRISP-DM phase 2
│   ├── 03_data_preparation.py         CRISP-DM phase 3
│   ├── 04_modeling.py                 CRISP-DM phase 4
│   ├── 05_evaluation.py               CRISP-DM phase 5
│   ├── 06_deployment.py               CRISP-DM phase 6
│   ├── run_all.py                     runs the six phases in order and checks the result
│   ├── check_reproducibility.py       compares a run with the reference values, value by value
│   ├── make_report.py                 rebuilds every table and figure from the stored metrics
│   ├── predict.py                     scores new houses with the saved model
│   ├── ames/                          the library behind the phase scripts (see the table below)
│   ├── legacy/                        the original study as archived, for the replicability test
│   ├── experiments/                   the experiment on processor kernels and thread counts
│   └── literature/                    the scripts of the literature search
│
├── notebooks/                         Jupyter notebooks for analysis and visualization
│   └── 01_... to 06_....ipynb         one per phase, stored with their outputs
│
├── outputs/                           model outputs, evaluation metrics, and visualizations
│   ├── metrics/                       one JSON file per phase; results.json (all phases); predictions.npz
│   │   └── replication/               records of the reruns of the original study
│   ├── tables/                        every table as CSV, and results_summary.md
│   ├── figures/                       the four figures (PDF and PNG)
│   ├── models/                        the fitted model, its metadata, and MODEL_CARD.md
│   ├── reference/                     frozen reference values for check_reproducibility.py
│   └── logs/run_all.log               log of the reference run
│
└── tests/test_project.py              quick tests of the data, the split, leak safety, the statistics, and the model
```

The four folders required by the project are `data/`, `scripts/`, `notebooks/`, and `outputs/`. Everything needed to
rerun the project is inside the repository.

The library `scripts/ames/` has one module per phase and a few shared ones:

| Module | Phase | Content |
|---|---|---|
| `business.py` | 1 | The project brief as data: problem, objective, questions, success criteria, risks; summary of the literature audit |
| `config.py` | 1 | The seed (7255), the paths, and every setting of the evaluation protocol |
| `understanding.py` | 2 | Descriptive facts, data-quality checks, the data dictionary |
| `data.py` | 2, 3 | Loading with the hash check; the stratified split |
| `preparation.py` | 3 | The transformers of the feature ladder S0 to S5 and the two learners |
| `modeling.py` | 4 | The ladder, the credit of each step in every order (Shapley values), boosting settings, nested feature elimination |
| `metrics.py` | 4, 5 | RMSLE and dollar errors, the shared folds, the corrected interval of Nadeau and Bengio (2003), the paired bootstrap |
| `selection.py` | 4, 5 | Recursive feature elimination (Guyon et al., 2002) with the one-standard-error rule; stability of the selected sets |
| `evaluation.py` | 5 | Hold-out set, leak and negative controls, diagnostics, power, 100 partitions, later years, neighborhoods, kinds of sale |
| `deployment.py` | 6 | The final fit, error bands, input checks, scoring |
| `report.py` | 5, 6 | Headline values, the results table of this README, the assessment against the success criteria, the model card |
| `figures.py` | 2, 3, 5 | The four figures |
| `pipeline.py` | all | Shared plumbing: the data and split in memory, the metrics files, the cache between phases |
| `notebook.py` | all | Small helpers for the notebooks |

Two names come from the course: **a3** is the original study of these data (Assignment 3), archived unchanged in
`scripts/legacy/`, and **a5** is a later rebuild of that study from its written report alone (Assignment 5). Both
appear in file names and in keys of `results.json`.

## How to Run the Project

The steps below were tested on Linux (x86-64) with Python 3.13. The code states paths, text encodings, and line
endings explicitly so that it does not depend on the operating system, but it was not tested on Windows or macOS.
Commands are run from the repository folder.

**1. Get the repository.**

```bash
git clone https://github.com/alfredqbit/ames-housing-crisp-dm.git
cd ames-housing-crisp-dm
```

**2. Create an environment and install the dependencies.**

```bash
python3.13 -m venv .venv               # Windows: py -3.13 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

With conda: `conda create -n ames python=3.13`, then `conda activate ames` and `pip install -r requirements.txt`.

**3. Check the installation (a few seconds).** The 12 tests verify the data file, rebuild the split, refit two
models and compare them with the reference values, and check the leak safety of the preparation, the statistics, and
the saved model.

```bash
python -m pytest tests -q              # or: python tests/test_project.py
```

**4. Optional: a quick trial run (about 5 minutes).** Reduced settings (fewer repetitions, partitions, and trees)
exercise every phase. The files of a quick run end in `_fast` and never overwrite the reported outputs; its numbers
are not the reported ones.

```bash
AMES_FAST=1 python scripts/run_all.py  # Windows PowerShell: $env:AMES_FAST=1; python scripts/run_all.py
```

**5. Run the project (about 35 minutes on two processor cores).**

```bash
python scripts/run_all.py
```

The script runs the six phases in order, prints a time for each, and ends with the comparison of step 7. The log is
written to `outputs/logs/run_all.log`.

**6. Or run one phase at a time.** Each script states in its first lines what it reads and writes.

```bash
python scripts/01_business_understanding.py
python scripts/02_data_understanding.py
python scripts/03_data_preparation.py
python scripts/04_modeling.py          # about 11 minutes
python scripts/05_evaluation.py        # about 23 minutes; needs phase 4 to have run on this machine
python scripts/06_deployment.py
```

`python scripts/run_all.py --from 5` starts at a given phase, and `--only 2` runs one phase.
`python scripts/make_report.py` rebuilds every table and figure from the stored metrics in seconds, without refitting
a model.

**7. Compare the run with the reference values.**

```bash
python scripts/check_reproducibility.py
```

The script compares every value of `outputs/metrics/results.json` and every per-house prediction with the frozen
copies in `outputs/reference/`, and reports how many are identical. See
[Reproducibility of this repository](#reproducibility-of-this-repository) for what to expect.

**8. Open the notebooks.** The notebooks are stored with their outputs, so they can be read on GitHub without running
anything. To execute them again after a run:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

To work in them interactively, install a front end (`pip install notebook`) and start `jupyter notebook notebooks/`.
The notebooks read what the scripts wrote under `outputs/` and take a few seconds each.

**9. Score houses with the saved model.**

```bash
python scripts/predict.py data/processed/example_new_houses.csv
python scripts/predict.py my_houses.csv --output my_predictions.csv
```

The input needs the 79 predictor columns of the Ames file. For every house the script prints the predicted price, an
empirical 90% band, and flags for houses outside what was evaluated. Read
[`outputs/models/MODEL_CARD.md`](outputs/models/MODEL_CARD.md) before relying on a prediction.

**Settings.** Three environment variables change how the scripts run, and none of them changes the results:

| Variable | Effect |
|---|---|
| `AMES_FAST=1` | Quick trial run with reduced settings; files end in `_fast` |
| `AMES_JOBS=n` | Number of worker processes (default 2) |
| `AMES_DATA=path` | Another location of `train.csv`; the hash check still applies |

## Dependencies

Python 3.13 and the packages below. [`requirements.txt`](requirements.txt) pins the versions of every package that the
project imports. [`requirements-lock.txt`](requirements-lock.txt) records the complete environment of the reference
run, 67 packages with their indirect dependencies, for an exact rebuild (`pip install -r requirements-lock.txt`).

| Package | Version | Used for |
|---|---|---|
| numpy | 2.5.3 | arrays and linear algebra |
| pandas | 3.0.5 | reading the data, tables |
| scipy | 1.18.1 | distributions for intervals and power |
| scikit-learn | 1.9.1 | pipelines, ridge regression, gradient boosting, cross-validation, feature elimination |
| matplotlib, pillow | 3.11.2, 13.0.0 | figures and their PNG files |
| joblib | 1.6.0 | worker processes, saving the model |
| threadpoolctl | 3.7.0 | limiting the linear algebra library to one thread |
| nbconvert, ipykernel | 7.17.2, 7.4.0 | executing the notebooks |
| pytest | 9.1.1 | running the tests (optional: the test file also runs without it) |

Tools: `git` to clone the repository. A complete run needs about 35 minutes on two processor cores and about 1 GB of
memory. No GPU and no network access are needed after installation.

Only the optional rerun of the archived original study (`scripts/legacy/README.md`) needs more: the package
`imbalanced-learn` (0.14.2) and, for one diagram, the Graphviz program `dot`.

## Results and Insights

RMSLE is the root mean squared error of log price; 0.11 means a typical error near 11% of the price. Intervals in
brackets are 95% intervals: for cross-validation, the corrected resampled *t* interval over 10 shared folds (Nadeau &
Bengio, 2003); for the hold-out set, percentile intervals from 2,000 paired bootstrap resamples. Negative differences
are improvements, and differences are computed before rounding. Four houses above 4,000 sq ft produce about a third
of the squared error of ridge regression, so every error is reported for all test houses and for those at or below
4,000 sq ft. The table is generated from `outputs/metrics/results.json` by `scripts/make_report.py --readme`.

<!-- results:start -->
| Question | Analysis | Result |
|---|---|---|
| RQ1 | Ridge regression, whole ladder (S0 to S5), all test houses | RMSLE 0.1518 to 0.1374: −0.0143 [−0.0251, −0.0035], about 9% of the error |
| RQ1 | Ridge regression, test houses at or below 4,000 sq ft | RMSLE 0.1262 to 0.1131: −0.0131 [−0.0194, −0.0067]; mean absolute error lower by $2,082 [1,283, 2,881] per house |
| RQ1 | Gradient boosting, whole ladder, all test houses | RMSLE 0.1343 to 0.1327: −0.0017 [−0.0121, 0.0087] (not distinguishable from zero) |
| RQ1 | Credit over all 120 orders of the five steps (ridge, houses at or below 4,000 sq ft) | outlier rule −0.0059 [−0.0111, −0.0008], 46% of the gain; log and scaling −0.0036 [−0.0050, −0.0023]; feature creation −0.0025 [−0.0051, 0.0000] (−0.0065 when added first, −0.0003 when added last) |
| RQ1 | Hold-out set (292 houses), ridge regression | RMSLE 0.1159 original, 0.1131 engineered: −0.0028 [−0.0097, 0.0043] (one hold-out set cannot show the gain) |
| RQ1 | Hold-out set (292 houses), gradient boosting | RMSLE 0.1225 original, 0.1162 engineered: −0.0063 [−0.0134, −0.0000] (the interval ends at zero after rounding); over 100 new partitions the difference is negative in 63 |
| RQ1 | Boosting minus ridge on the engineered features (houses at or below 4,000 sq ft) | 0.0103 [0.0049, 0.0158] at the fixed settings; 0.0035 [−0.0055, 0.0126] at the best of 12 settings |
| RQ2 | Recursive feature elimination nested in the folds | keeps a median of 60.5 columns (40 to 76) of about 251; RMSLE 0.1376 against 0.1374: 0.0001 [−0.0074, 0.0077]; two folds share 53% of their selected columns |
| RQ2 | Leak control: selection made once on all development rows | would have reported 0.1307, lower by 0.0068 [0.0035, 0.0101] and seemingly better than the full model |
| RQ2 | Leak control: preprocessing fitted once on all development rows | changes the error by 0.0006 [−0.0016, 0.0028] |
| RQ3 | Replicability: archived code of the original study rerun without change | 34 of 90 configurations changed, by at most 0.0003, with one thread; all 90 identical with the original two threads |
| RQ3 | Reproducibility: 100 new partitions | engineered features lower the hold-out RMSLE of ridge in 98 and of boosting in 63; the selected subset is worse than the full model in 81; boosting beats ridge in 31 |
| RQ3 | Why cross-validation and the hold-out set disagree | hold-out RMSLE of the engineered ridge model averages 0.1120 in the 33 partitions without a house above 4,000 sq ft in the hold-out set and 0.1407 in the 67 with one |
| RQ3 | Power of one hold-out set of 292 houses | detects the ridge gain with probability 0.73 and the boosting gain with probability 0.22 |
| RQ3 | Generalizability: later years (train 2006 to 2008, test 2009 and 2010) | ridge RMSLE 0.1267, 12% above the mean of 100 random splits of the same sizes (2 of them as high); boosting 6% above |
| RQ3 | Generalizability: neighborhoods absent from training | error 11% higher than on random folds for ridge, 11% for boosting |
| RQ3 | Generalizability: kind of sale | ridge RMSLE 0.0973 on normal sales and 0.1650 on the others (1.7 times), which are 18% of the houses and 39% of the squared error |
| Diagnostics | Related features | 254 columns act as 144 effective parameters; 11 pairs correlate at .99 or more; the coefficient of living area is 0.032 with its related columns and 0.075 without three of them; shuffling the seven floor-area columns together raises the error 2.5 times as much as the sum of shuffling each alone |
<!-- results:end -->

![Ladder, credit by order, and elimination path](outputs/figures/fig3_ladder.png)

*Figure 3. Panel A: change in cross-validated RMSLE from the original features at each rung, for both learners.
Panel B: change credited to the step that each rung adds, when the step is added first, in every order (Shapley
value), and last. Panel C: inner cross-validated RMSLE of ridge regression as columns are eliminated five at a time.*

![The analysis on 100 new partitions](outputs/figures/fig4_replication.png)

*Figure 4. The analysis repeated on 100 new partitions of the data. Panel A: hold-out error of the engineered ridge
model, by whether the hold-out set contains a house above 4,000 sq ft. Panel B: each point is the difference between
two models on one hold-out set.*

![Exploratory graphs](outputs/figures/fig1_data.png)

*Figure 1. Exploratory graphs that shaped the design: four very large houses, price by quality, and the overlap of
the size measures.*

### Insights

**The gain is real for a linear model, small, and mostly not where it is usually credited.** The whole ladder lowers
the error of ridge regression by about a tenth, and the interval excludes zero. On all test houses, no single rung
can be told apart from the rung before it. Averaged over all orders of the steps, nearly half of the gain belongs to the rule that removes
four houses from the training rows, and feature creation earns most of its credit only when it is added first. The
practical lesson is to look for influential cases before engineering features, and to test each step with an interval
and in more than one order.

**A flexible learner does not need these features.** For gradient boosting, which builds interactions and thresholds
itself, no step in any order changes the cross-validated error detectably, and the first hold-out set and the 100
partitions point to a small gain at most. Which learner is better depends on the settings of boosting and on whether
a very large house is in the test set, so no single algorithm is best.

**Feature selection gives a smaller model, not a better one.** A quarter of the columns give nearly the same error.
One cross-validation cannot tell the subset from the full model, but over 100 partitions the subset is worse most of
the time. The selected set changes with the sample, and a coefficient is a share among related columns, so a selected
set is not a list of the features that matter.

**Leakage in selection matters; leakage in simple preprocessing does not, here.** Selecting the columns once before
the folds would have shown the subset ahead of the full model. Fitting medians and scaling constants once on all rows
changes almost nothing in a sample of this size. The design was able to detect both, and it finds no signal in
shuffled prices.

**One hold-out set is one draw.** The first hold-out set shows a difference that cannot be told from zero and an
error below the cross-validated one. Both are explained by its composition, since none of the four very large houses
fell into it, and by its size. Repeated cross-validation with a corrected interval is the basis for a choice between
models; a single hold-out set of this size is a final check.

**A random split overstates the accuracy to expect in use.** The error is about a tenth higher on later years and on
neighborhoods absent from training, and 1.7 times as high on sales that are not normal. The deployed model therefore
flags such houses, and its error band, which holds for normal sales, is too narrow for the others
([model card](outputs/models/MODEL_CARD.md)).

**The same code can give different digits.** The archived original study, rerun with the same data and package
versions, changed the fourth decimal of some results when the linear algebra library used one thread instead of two.
All phases of this repository therefore run their linear algebra on one thread, and the comparison script reports
exactly what a rerun reproduces.

### Assessment against the success criteria

Phase 1 fixed eight rules for judging the results, and phase 5 applied them
([`05_success_criteria_assessment.csv`](outputs/tables/05_success_criteria_assessment.csv); notebook 5 shows the table).
In short: the gain criterion is met for ridge regression and not for gradient boosting; the selection is not without
loss; the archived code replicates exactly once its thread count is restored; the direction of the ridge gain
reproduces on new partitions; and the limits of generalization are measured, not assumed.

### Reproducibility of this repository

The values in `outputs/reference/` are the ones reported in the paper. Two complete runs of this repository were
compared with them.

**The same kind of processor.** The metrics and predictions under `outputs/metrics/` come from one run of
`python scripts/run_all.py` in a fresh copy of the repository that contained no outputs, with a fresh virtual
environment built from `requirements.txt`, on the processor family of the reference run (for which the linear algebra
library OpenBLAS selects its `SkylakeX` kernel). The run took 33 minutes on two cores (`outputs/logs/run_all.log`) and
ended with:

```
results.json: 12,972 values compared
  identical                                   12,972
predictions.npz: 13,432 of 13,432 per-house values identical in 16 arrays
headline values: 134 of 134 agree as printed
success criteria: 8 of 8 verdicts unchanged
package versions: as in the reference
linear algebra kernel: SkylakeX (as in the reference)
RESULT: IDENTICAL. Every value of the run equals the reference value.
```

Every table, every figure, the model file, and the model card follow from those metrics:
`python scripts/make_report.py` rebuilds the tables, the model file, the model card, and the PDF figures byte for
byte and the PNG figures pixel for pixel, and the four figures are identical, pixel for pixel, to those of the paper.
In the same environment the 12 tests pass, the quick trial run completes, and the six notebooks execute without
error.

**Another kind of processor.** On a processor without AVX-512, which includes most laptops, OpenBLAS selects another
kernel, and floating-point sums are then added in another order. To see what a rerun reports in that case, the
project was run again with the `Haswell` kernel forced (`OPENBLAS_CORETYPE=Haswell python scripts/run_all.py`):

```
results.json: 12,972 values compared
  identical                                    6,262
  relative difference up to 1e-9               3,471
  relative difference 1e-9 to 1e-6             2,443
  relative difference 1e-6 to 1e-3               378
  relative difference above 1e-3                 417
  text or logical values that differ               1
predictions.npz: 8,225 of 13,432 per-house values identical in 16 arrays (largest difference 4.5e-08 in log price)
headline values: 130 of 134 agree as printed; 4 within one unit of the last printed digit
    creation_first: reference -0.0065, run -0.0066
    shapley_imputation: reference -0.0002, run -0.0001
    shapley_logscale_ci: reference [-0.0050, -0.0023], run [-0.0050, -0.0022]
    shapley_rule_share: reference 46%, run 45%
success criteria: 8 of 8 verdicts unchanged
linear algebra kernel: Haswell; the reference used SkylakeX
RESULT: REPRODUCED. Digits differ (another kernel of the linear algebra library); every headline value agrees as
printed or within one unit of its last printed digit, and every verdict is unchanged.
```

About half of the values are bit-identical, and the others differ. The larger differences sit in the rungs that fit
ridge regression to unscaled columns, where the choice of the penalty in a single fold can flip; in one fold the
feature selection also keeps the other of two complementary indicator columns. Four of the 134 headline values move
by one unit of their last printed digit, and no verdict changes. The full output is in
[`outputs/metrics/replication/other_kernel_check.log`](outputs/metrics/replication/other_kernel_check.log).

`check_reproducibility.py` therefore ends with one of three results: **IDENTICAL** (every value equals the reference
value), **REPRODUCED** (digits differ, and every headline value agrees as printed or within one unit of its last
printed digit, with every verdict unchanged), or **DIFFERENT** (a headline value or a verdict changed, which points to
another package version, another data file, or a change to the code). Its exit status is 0 for the first two. On
other operating systems and processor architectures the project was not run; the result should be REPRODUCED, and the
script says exactly what differs.

### Limits

The data cover one city over five years, so nothing here tests another market. The 100 partitions resample the same
1,460 houses and show sensitivity to the split, not performance on an independent sample. The corrected interval is
an approximation, and the intervals for single steps are not adjusted for their number. The boosting settings were
fixed in advance and scored at 12 settings, but not tuned inside the folds. The error bands of the deployed model are
empirical and were checked on one hold-out set.

## References

De Cock, D. (2011). Ames, Iowa: Alternative to the Boston housing data as an end of semester regression project.
*Journal of Statistics Education, 19*(3). https://doi.org/10.1080/10691898.2011.11889627

Guyon, I., Weston, J., Barnhill, S., & Vapnik, V. (2002). Gene selection for cancer classification using support
vector machines. *Machine Learning, 46*(1–3), 389–422. https://doi.org/10.1023/A:1012487302797

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science.
*Patterns, 4*(9), Article 100804. https://doi.org/10.1016/j.patter.2023.100804

Mayer, M., Bourassa, S. C., Hoesli, M., & Scognamiglio, D. (2019). Estimation and updating methods for hedonic
valuation. *Journal of European Real Estate Research, 12*(1), 134–150. https://doi.org/10.1108/JERER-08-2018-0035

Montoya, A., & DataCanary. (2016). *House prices – Advanced regression techniques* [Data set]. Kaggle.
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
https://doi.org/10.1023/A:1024068626366

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P.,
Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011).
Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*(85), 2825–2830.
https://jmlr.org/papers/v12/pedregosa11a.html

Shapley, L. S. (1953). A value for *n*-person games. In H. W. Kuhn & A. W. Tucker (Eds.), *Contributions to the
theory of games* (Vol. 2, pp. 307–317). Princeton University Press. https://doi.org/10.1515/9781400881970-018

Wirth, R., & Hipp, J. (2000). CRISP-DM: Towards a standard process model for data mining. *Proceedings of the 4th
International Conference on the Practical Applications of Knowledge Discovery and Data Mining*, 29–39.

## License and Citation

The code is released under the [MIT License](LICENSE). The data file belongs to its owners and is not covered by that
license (see [`data/README.md`](data/README.md)). To cite the repository, see [`CITATION.cff`](CITATION.cff).
