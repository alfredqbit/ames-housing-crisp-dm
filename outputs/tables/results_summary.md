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
