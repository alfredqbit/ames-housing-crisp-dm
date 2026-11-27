# The original study, as archived

This folder holds the evidence for the replicability test of the project (CRISP-DM phase 5, research question 3):
the code of the original feature-engineering study exactly as it was archived, its stored results, and the tools
that compare a rerun with them. Nothing here is used by the six phase scripts except the stored records.

Names: **a3** is the original study (course Assignment 3), and **a5** is a later rebuild of that study from its
written report alone (course Assignment 5).

| File | What it is |
|---|---|
| `a3_pipeline.py` | The original study: one script of 1,157 lines, unchanged. It evaluates 90 regression configurations (combinations of preprocessing and algorithm), among them the six rungs of the feature ladder that this repository reorganizes into modules. |
| `a3_results_archived.json` | Every number that the script stored when it first ran. |
| `compare_rerun.py` | Compares the results of a rerun with the archived results, value by value. |
| `a5_rebuild_record.json` | Hold-out results of the rebuild and the ways in which it differs from the original (the split rule, 4 of 20 created features, and four other choices). |

The outcome of the reruns is in `outputs/metrics/replication/`:

| File | Content |
|---|---|
| `a3_rerun_summary.json` | Summary of both reruns (copied into `results.json` by phase 5) |
| `a3_rerun_comparison.json` | Rerun on one thread against the archive, value by value |
| `a3_rerun_t2_comparison.json` | Rerun on two threads against the archive |
| `a3_claims_rerun.log`, `a3_claims_rerun_t2.log` | The archive's own checks of the 109 statements of its report, run on each rerun |
| `kernel_sensitivity.json`, `.log` | Three rungs of the ladder under nine combinations of processor kernel and thread count |

## What the reruns showed

With the same code, data, and package versions, a rerun on one thread changed the cross-validated RMSLE of 34 of
the 90 configurations, by at most 0.0003, and changed none of the 109 scripted statements. A rerun on two threads,
the setting of the original run, reproduced every configuration exactly. The cause is the order of floating-point
additions in the linear algebra library, which depends on the number of threads and on the processor-specific
kernel. The affected fits use unscaled columns. This is why every phase script of this repository runs its linear
algebra on one thread.

## Rerunning the archive

The archive needs one package beyond `requirements.txt`: `imbalanced-learn` (version 0.14.2 was used). The Graphviz
program `dot` is optional; without it the script skips one diagram. The script reads the data file named in `A3_DATA`
and writes `results.json` and a folder `fig/` into the current folder, so run it in an empty working folder (20 to 40
minutes):

```bash
mkdir rerun && cd rerun
A3_DATA=../data/raw/train.csv OPENBLAS_NUM_THREADS=2 python ../scripts/legacy/a3_pipeline.py
python ../scripts/legacy/compare_rerun.py ../scripts/legacy/a3_results_archived.json results.json comparison.json
```

Two threads is the thread count of the original run; with `OPENBLAS_NUM_THREADS=1` the digits described above
change. The variable applies to NumPy builds that use OpenBLAS (the wheels from PyPI). Wall-clock timings are stored
in the results and always differ; `compare_rerun.py` lists them apart.
