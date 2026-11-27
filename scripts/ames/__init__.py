"""ames: the library behind the six CRISP-DM phase scripts of this repository.

    business        the project brief and the audit of published studies        (1 Business Understanding)
    config          seed, paths, evaluation protocol                           (1; read by all phases)
    understanding   descriptive facts, quality checks, the data dictionary      (2 Data Understanding)
    data            loading, hash check, development/hold-out split             (2 and 3)
    preparation     the transformers of the feature ladder S0 to S5             (3 Data Preparation)
    modeling        the ladder, credit by order, boosting settings, nested RFE  (4 Modeling)
    metrics         RMSLE, dollar errors, folds, corrected interval, bootstrap  (4 and 5)
    selection       recursive feature elimination with the one-SE rule          (4 and 5)
    evaluation      hold-out, controls, partitions, later years, neighborhoods  (5 Evaluation)
    deployment      the fitted model, error bands, input checks, predictions    (6 Deployment)
    report          headline values, results table, criteria, model card        (5 and 6)
    figures         the four figures                                            (2, 3, and 5)
    pipeline        files and cache shared by the phase scripts                 (all phases)
    notebook        small helpers for the notebooks
"""
__version__ = "1.1.0"
