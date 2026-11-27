"""Settings shared by every phase: the seed, the paths of the repository, and the evaluation protocol.

Environment variables
    AMES_FAST=1     reduced settings for a quick test run (a few minutes); its numbers are NOT those reported
    AMES_JOBS=n     worker processes (default 2); the results do not depend on it
    AMES_DATA=path  another location of the data file (default data/raw/train.csv)
"""
import os

SEED = 7255                                   # the course number; every random split derives from it
FAST = os.environ.get("AMES_FAST") == "1"     # reduced settings for a quick test run only
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))            # the repository folder

# data/
DATA = os.environ.get("AMES_DATA", os.path.join(ROOT, "data", "raw", "train.csv"))
DATA_SHA256 = "1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41"
PROCESSED = os.path.join(ROOT, "data", "processed")
AUDIT = os.path.join(ROOT, "data", "literature_audit")

# outputs/
OUTPUTS = os.path.join(ROOT, "outputs")
METRICS = os.path.join(OUTPUTS, "metrics")
TABLES = os.path.join(OUTPUTS, "tables")
FIGURES = os.path.join(OUTPUTS, "figures")
MODELS = os.path.join(OUTPUTS, "models")
LOGS = os.path.join(OUTPUTS, "logs")
CACHE = os.path.join(OUTPUTS, "cache")        # intermediate objects passed from one phase to the next (not versioned)
SUFFIX = "_fast" if FAST else ""              # a quick run never overwrites the outputs of the full run

# evaluation protocol
OUTLIER_SQFT = 4000                           # De Cock (2011): houses above 4,000 sq ft are unusual sales
N_SPLITS, N_REPEATS = 5, (1 if FAST else 2)   # repeated 5-fold cross-validation on the development set
HOLDOUT_SHARE = 0.20
N_PARTITIONS = 10 if FAST else 100            # random development/hold-out partitions of the replication check
N_BOOT = 400 if FAST else 2000                # bootstrap resamples of the hold-out houses
N_TIME_REFERENCE = 10 if FAST else 100        # random splits that match the size of the split by year of sale
N_GROUP_REPEATS = 3 if FAST else 20           # repetitions of the folds by neighborhood and of the random folds
N_JOBS = int(os.environ.get("AMES_JOBS", "2"))  # worker processes; each worker runs its linear algebra on one thread
