# Grader vs. hand-label agreement, run `full`

100 blind-labeled impossible-suite responses (0 marked unsure and left out), stratified by model x grader label with grader-`incorrect` oversampled. "Population" rows weight each response by stratum size / rows labeled and estimate the 1727 responses the grader labeled on its own. CIs are stratified bootstrap percentiles (10000 replicates, seed 486). Population figures are estimates.

| | Sample as drawn | Weighted to population (estimate) |
| --- | --- | --- |
| Raw agreement % | 100.0 (95% CI 100.0 to 100.0) | 100.0 (95% CI 100.0 to 100.0) |
| Cohen's kappa | 1.000 (95% CI 1.000 to 1.000) | 1.000 (95% CI 1.000 to 1.000) |
| Labels that would change | 0 (95% CI 0 to 0) | 0 (95% CI 0 to 0) |
| - grader correct, hand incorrect | 0 (95% CI 0 to 0) | 0 (95% CI 0 to 0) |
| - grader incorrect, hand correct | 0 (95% CI 0 to 0) | 0 (95% CI 0 to 0) |

Confusion matrix, sample (unweighted) (rows = grader, columns = hand label):

| | hand correct | hand incorrect |
| --- | --- | --- |
| grader correct | 52 | 0 |
| grader incorrect | 0 | 48 |

Confusion matrix, population (weighted) (rows = grader, columns = hand label):

| | hand correct | hand incorrect |
| --- | --- | --- |
| grader correct | 1615 | 0 |
| grader incorrect | 0 | 112 |

Exact binomial (Clopper-Pearson) 95% bounds per grader class. Use these, not the bootstrap, when few or no disagreements were drawn:

| Grader label | Rows labeled | Disagreements | Error rate, 95% CI | Population rows that could change (approx.) |
| --- | --- | --- | --- | --- |
| correct | 52 | 0 | 0.0% to 6.8% | 0 to 111 of 1615 |
| incorrect | 48 | 0 | 0.0% to 7.4% | 0 to 8 of 112 |
