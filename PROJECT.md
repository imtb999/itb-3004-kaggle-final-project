# Project report

## Submission details

- Project title: Day-ahead forecasting of hourly bike rentals
- Target level (A, B, or D): A
- Kaggle competition or dataset URL: https://www.kaggle.com/datasets/lakshmi25npathi/bike-sharing-dataset
- Repository URL: https://github.com/imtb999/itb-3004-kaggle-final-project

**Result.** On October–December 2012, data the models had never seen, a small neural network predicts hourly rentals with a mean absolute error (MAE) of 40.6 bikes. Repeating last week's count gives 72.0. Averaging five networks with a boosting model, an idea from a second paper, cuts validation error by 11% and makes the forecast more stable. On the test period its gain over one network is small and not statistically clear.

## Prediction task and data

**Question.** At midnight, how many bikes will be rented in each hour of the coming day?

**Intended use.** A bike-share operator could use the forecast to plan how many bikes to move between stations and how many staff to schedule. The data cover the whole city, so the forecast says nothing about single stations.

- **Target:** `cnt`, total rentals in an hour. This is a regression task.
- **Unit of observation:** one hour in the Capital Bikeshare system, Washington, D.C.
- **Size:** 17,379 hours from 1 January 2011 to 31 December 2012.
- **Licence:** the Kaggle page lists the licence as "Unknown". The original [UCI page](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) publishes the data under CC BY 4.0, which allows reuse with attribution. The code therefore downloads the UCI file.
- **Access:** `src/data.py` downloads `hour.csv` without a login and verifies its checksum. The data are not committed to this repository.

## Data preparation and split

**Data issues**

| Issue | What we did |
|---|---|
| `casual` + `registered` = `cnt` in every row, so together they reveal the answer | Dropped both when loading |
| No empty cells, but 165 hours have no row (for example, 29 October 2012, during Hurricane Sandy, has one row) | Looked up past counts by date and hour, not by row position |
| Mean demand rose from 2011 to 2012 (June: 199 to 282 rentals per hour) | Split by time and added features with recent demand |
| The target is skewed (skewness 1.28, maximum 977) | Compared raw and log targets |
| Suspicious weather values: humidity is 0 on 10 March 2011 (22 hours), "feels like" temperature is stuck at one value on 17 August 2012 (24 hours), and wind speed is 0 in 12.5% of rows | Left unchanged and noted as a limitation |
| Heavy rain or snow (`weathersit` = 4) occurs in only 3 hours | Kept them; we draw no conclusion about this group |

**Features (13).** Nine describe the calendar and weather: hour, weekday, working day, holiday, weather type, temperature, "feels like" temperature, humidity and wind speed. Four describe past demand:

- the same hour yesterday;
- the same hour one week ago;
- the same hour on the latest earlier day of the same type (working or non-working);
- mean demand over the previous seven days.

We left out year, month and season. In the first validation window December is new to the model, and recent demand already carries the trend.

**Split**

| Part | Period | Hours |
|---|---|---:|
| Warm-up, not used for training | 1–14 January 2011 | 324 |
| Development (training and validation) | 15 January 2011 – 30 September 2012 | 14,887 |
| Test | 1 October – 31 December 2012 | 2,168 |

Development data form five validation windows of two months each, from December 2011 to September 2012. Each model trains on everything before its window. A random split would mix neighbouring hours and days between training and validation and would hide the growth in demand.

**Leakage checks**

- Past-demand features use only days before the forecast day. A test replaces all counts from a chosen day onward with 1,000,000 and confirms that features up to that day do not change.
- Imputation, scaling, encoding and target transforms are fitted inside each training window.
- Another test confirms that training always ends before validation starts and that validation never reaches the test period.
- The test period was scored only after the first model and its settings were fixed. The improved model was designed after that first test and then scored once; see below.

## Metric, baseline, and experiments

**Metric.** MAE, lower is better. It reads directly as "bikes per hour", and unlike RMSE it does not let a few peak hours dominate. RMSE and R² are reported as secondary metrics.

**Baselines.** "Hourly mean" predicts the training average for that hour and day type. "Last week" repeats the count from the same hour seven days earlier.

**Model families.** Ridge regression is linear. Gradient boosting (`HistGradientBoostingRegressor`) is an ensemble of trees. The MLP is a neural network with hidden layers of 128 and 64 units. Ridge and the MLP receive one-hot categories and scaled numbers. Boosting receives the original columns.

**Best setting of each family, validation MAE by window**

| Model | Dec–Jan | Feb–Mar | Apr–May | Jun–Jul | Aug–Sep | Mean | SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MLP, alpha = 0.1** | 31.5 | 37.4 | 46.9 | 41.3 | 37.3 | **38.9** | 5.7 |
| Boosting, raw target, 63 leaves | 30.0 | 40.0 | 50.4 | 41.5 | 39.5 | 40.3 | 7.2 |
| Ridge, alpha = 100 | 36.3 | 45.2 | 51.8 | 58.2 | 48.3 | 48.0 | 8.1 |
| Baseline: last week | 50.9 | 56.4 | 63.0 | 61.3 | 51.8 | 56.7 | 5.4 |
| Baseline: hourly mean | 43.4 | 62.8 | 112.5 | 118.3 | 125.7 | 92.5 | 37.0 |

SD is the standard deviation across the five windows. MLP scores are averages over three random seeds. All 14 trained configurations are in [results/validation.csv](results/validation.csv).

![Validation error by model, with single windows as dots](results/figures/validation.png)

**One modelling choice at a time.** Each row changes one setting of the same boosting model (log target, 31 leaves, all 13 features).

| Boosting variant | Mean MAE | SD |
|---|---:|---:|
| Reference | 43.5 | 8.5 |
| Without past-demand features | 73.9 | 16.9 |
| Raw target instead of log | 40.9 | 7.5 |
| 15 leaves | 44.4 | 8.7 |
| 63 leaves | 42.0 | 7.8 |

Past demand matters most. Without it, boosting does worse than simply repeating last week.

**Selection.** We chose the MLP with alpha = 0.1 because it has the lowest mean validation MAE. Its lead over boosting is 1.4 bikes, with a lower error in 4 of 5 windows. This lead is not reliable. In the later five-seed runs of the same settings it shrinks to 0.75 bikes and 3 of 5 windows, and in April–May the MLP score varies by 8.5 bikes (SD) between seeds. We treat the two models as practically tied and keep the choice made by the rule. April–May is the hardest window for both.

## Final result and limitations

The selected model was retrained on all development data and scored on the test period.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **MLP** (mean of 5 seeds) | **40.6** ± 1.4 | 64.6 | 0.90 |
| Baseline: last week | 72.0 | 119.6 | 0.65 |
| Baseline: hourly mean | 78.7 | 118.3 | 0.66 |

± is the standard deviation across seeds. Compared with last week's count, the MLP lowers MAE by 31.4 bikes (95% interval 20.2 to 43.2, from resampling the test period in seven-day blocks).

![Actual and predicted daily means in the test period](results/figures/test_days.png)

**Errors by group**

| Group | Hours | Mean rentals | MAE | MAE / mean rentals |
|---|---:|---:|---:|---:|
| Working day | 1,449 | 231 | 39.9 | 17% |
| Weekend or holiday | 719 | 195 | 42.1 | 22% |
| Clear weather | 1,224 | 237 | 37.4 | 16% |
| Mist or cloud | 784 | 208 | 41.7 | 20% |
| Light rain or snow | 160 | 137 | 60.4 | 44% |

Light rain or snow is the weakest weather type: demand is lower but the error is higher. The largest absolute errors by time of day come at 16:00–19:00 (MAE 73.5), when demand also peaks. Hours with more than 400 rentals are underpredicted by 72 on average, and the whole test period by 17.5. All groups are in [results/test_groups.csv](results/test_groups.csv).

![Relative error by hour and weather](results/figures/test_groups.png)

**Failure case.** On 24 December 2012 the model predicted 112 rentals per hour on average, and the actual mean was 40. The data mark this date as an ordinary working day, so the model has no sign that the city is quiet. The Friday after Thanksgiving (23 November) is also marked as a working day and is among the worst days. A feature for days next to holidays is the first thing to try.

**Kaggle result link:** N/A. This is a public dataset without a competition or leaderboard.

**Limitations**

- The weather columns contain observed weather. A real forecast made at midnight would use predicted weather, so real errors would probably be larger.
- The test covers one autumn and early winter in one city. It does not show how the model performs in spring, the hardest validation season.
- `cnt` records completed rentals. When stations run empty, true demand is higher than the data show.
- Days with only a few recorded hours distort the seven-day demand level for a week. This happened after Hurricane Sandy, inside the test period.
- Some weather values look wrong (see the data issues table) and were left as they are.
- Settings were chosen on the same five windows reported above, so validation scores are slightly optimistic. The test score is not affected.

### Improved model: an average of networks and boosting

After the results above, we used a second paper to improve the model (see [Improving the model](#improving-the-model-with-a-second-paper)). The improved model averages five MLPs with boosting. It was chosen on validation data, where it lowers MAE from 40.0 to 35.6.

| Test period, October–December 2012 | MAE | RMSE | R² |
|---|---:|---:|---:|
| One MLP (15 seeds) | 42.0 ± 1.3 | 66.3 | 0.89 |
| 5 MLPs (3 groups of seeds) | 40.5 ± 1.3 | 64.2 | 0.90 |
| **5 MLPs + boosting** (3 groups of seeds) | **40.5** ± 0.5 | 63.7 | 0.90 |

± is the standard deviation of the average MAE between groups of five seeds. The gain on the test period is 1.5 bikes, but its 95% interval runs from −0.6 to 3.6, so the test does not prove that the improved model is more accurate. Five MLPs without boosting score almost the same here, so on this period boosting added stability but no accuracy. The clear benefit of the mix is that its result depends much less on the random seed.

This was the second use of the test period, so the estimate is less strict than the first. One MLP scores 42.0 here and 40.6 in the table above because the first evaluation used 5 seeds that happened to be better than average. The error analysis above describes the single MLP.

## Reproduction steps

Tested with Python 3.12 on macOS (Apple silicon).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` runs the leakage tests and then these scripts in order:

| Step | Script | Output in `results/` |
|---|---|---|
| 1 | `src/validate.py` | `validation.csv`, `validation_runs.csv`, `selected.json` |
| 2 | `src/paper_experiment.py` | `paper_*.csv` |
| 3 | `src/final_test.py` | `test*.csv`, `test_gain.json` |
| 4 | `src/ensemble_experiment.py` | `ensemble_*.csv`, `ensemble_selected.json` |
| 5 | `src/plots.py` | `figures/` |

The data download automatically to `data/raw/hour.csv`. To use the Kaggle copy instead, place its `hour.csv` there; the script stops if the checksum differs from the UCI file. Seeds are fixed in the scripts: 0–2 for validation, 0–4 for the noise experiment and the first test, 0–14 for the ensemble experiment.

## Sources and assistance

- **Data:** Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894. Introduced in Fanaee-T, H. and Gama, J. (2013), "Event labeling combining ensemble detectors and background knowledge", *Progress in Artificial Intelligence*. https://doi.org/10.1007/s13748-013-0040-3
- **Papers:** both are cited in the last section.
- **Libraries:** NumPy, pandas, SciPy, scikit-learn, joblib and Matplotlib. Versions are in [requirements.txt](requirements.txt).
- **AI assistance:** Claude Code (Anthropic) wrote the code.
- No Kaggle notebooks or other external code were used.

## Defence materials

- Slides: [defence/slides.pptx](defence/slides.pptx), also as [PDF](defence/slides.pdf)

## Related machine learning paper (A level)

**Citation.** Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on tabular data?* [arXiv:2207.08815](https://arxiv.org/abs/2207.08815).

**Research question.** Why do tree-based models often beat neural networks on medium-sized tabular datasets, and which properties of the data explain it?

**Method.** The authors compare tree ensembles and neural networks on 45 datasets with the same random-search budget. They then change the data, for example by removing or adding features, to see which change affects which model.

**Key finding used here.** Adding features unrelated to the target widens the gap between trees and MLP-like networks, and removing unimportant features narrows it (Section 5.3).

**Limitation that matters here.** The feature experiments in Section 5 cover only classification with numerical features and measure accuracy. They do not show whether the same holds for regression or for forecasting over time.

**How our setting differs.** The paper's benchmark already includes this bike dataset (Appendix A.1, `Bike_Sharing_Demand`, 17,379 rows). The authors state that they removed time series, so they treated its rows as independent. We forecast later dates from earlier ones, add past-demand features, include categories, and measure the percentage change in MAE. This is a test under different conditions, not a replication.

**Idea we adapted.** We add columns of random Gaussian noise to the training and validation data and compare each model with and without them. Data windows, settings and seed numbers stay the same. We also run the opposite change: keep only the 7 most important features, ranked by a random forest on the training window. The code is in [src/paper_experiment.py](src/paper_experiment.py).

**Hypothesis, fixed before the run.** Adding 13 noise columns, as many as the original features, raises MAE by a larger percentage for the MLP than for boosting. We count it as supported if the mean difference is positive and it is positive in at least 4 of 5 windows.

**Result: change in MAE against the original 13 features**

| Training data | Model | MAE without noise | +13 noise | +26 noise | +52 noise |
|---|---|---:|---:|---:|---:|
| All days | Boosting | 40.3 | +3.1% | +3.5% | +4.5% |
| All days | MLP | 39.5 | +9.4% | +13.6% | +30.3% |
| 25% of days | Boosting | 48.4 | −0.3% | −0.4% | −0.0% |
| 25% of days | MLP | 46.4 | +16.4% | +30.3% | +47.5% |

Each value is the mean of five windows, with five seeds per window. The MLP score without noise differs slightly from the validation table because it uses five seeds instead of three.

![Change in MAE as noise columns are added](results/figures/noise.png)

**Main comparison (+13 columns, all days).** The rule is met, but only just. The MLP loses 6.4 percentage points more than boosting on average. By window the difference is +4.0, +0.0, −14.4, +15.7 and +26.7. The February–March value is +0.003, which is a tie in practice, and April–May goes the other way. Changing the seed alone can move the MLP result by more than the average effect, for example from −15.6% to +24.3% in February–March. The evidence at this noise level is weak. With 52 noise columns the difference is positive in all five windows and averages 25.9 points.

**Robustness check: less training data.** We repeated the comparison with a random 25% of training days. Smaller datasets leave a network fewer examples for learning which columns to ignore, so we expected a larger penalty. With 13 noise columns the MLP loses 16.8 points more than boosting, and the difference is positive in all five windows (9.9 to 27.6). The finding holds and is clearer.

**Where we agree with the paper.** Useless features hurt the MLP much more than the trees, and the harm grows with their number.

**Where we differ**

- Without noise, our MLP is level with boosting, whereas the paper finds trees ahead on average. Our 13 features were chosen by hand and few are useless, which may explain it.
- Removing features gave a mixed result. With all days, keeping 7 features raised MAE by 11.1% for the MLP and 5.0% for boosting, the opposite of the paper's pattern. With 25% of days the increases were 1.6% and 4.5%, which is the paper's direction, but only in 3 of 5 windows. Both models got worse on average, so the removed features still carried information.

**Limits of this experiment.** Model settings were not retuned after adding noise. The MLP trains for a fixed 40 passes over the data, so with 25% of the days it also makes fewer weight updates. The MLP receives one-hot categories, 45 columns in total, so 13 noise columns are 22% of its inputs but 50% of the inputs to boosting. New columns also change the network's random starting weights. The two models use different input encodings, so we compare each model with itself and then compare the changes.

### Improving the model with a second paper

**Citation.** Krogh, A. and Vedelsby, J. (1994). Neural Network Ensembles, Cross Validation, and Active Learning. *Advances in Neural Information Processing Systems 7*, 231–238. https://proceedings.neurips.cc/paper/1994/hash/b8c37e33defde51cf91e1e03e51657da-Abstract.html

**Problem it addresses.** The MLP depends heavily on its random seed: in April–May its MAE varied by 8.5 bikes (SD) between seeds. Boosting is about as accurate as the MLP but makes different errors.

**Theory.** For squared error and weights that are positive and sum to one, the paper proves that

> ensemble error = weighted average error of the members − ambiguity

Ambiguity is the variance of the members' predictions around their average. It is never negative, so the average is never worse than its members are on average. The gain grows when members disagree, and the authors suggest mixing different types of models to achieve this.

**Limitation.** The paper's experiments use a simple square wave with one input. The formula holds for squared error, while our main metric is MAE. For MAE, averaging also cannot be worse than the members' average error, but there is no such exact formula.

**What we did.** We compared one MLP, the average of five MLPs with different seeds, and a mix with half the weight on that average and half on boosting. Data windows and model settings are unchanged. Each version was repeated with three groups of five seeds, 15 networks per window, so the score of one MLP differs slightly from the earlier tables with three and five seeds. The code and the plan written before the run are in [src/ensemble_experiment.py](src/ensemble_experiment.py).

| Validation MAE | Dec–Jan | Feb–Mar | Apr–May | Jun–Jul | Aug–Sep | Mean |
|---|---:|---:|---:|---:|---:|---:|
| One MLP | 31.3 | 39.7 | 48.7 | 42.6 | 37.6 | 40.0 |
| 5 MLPs | 30.3 | 37.7 | 45.7 | 39.1 | 34.1 | 37.4 |
| **5 MLPs + boosting** | 28.2 | 37.7 | 40.3 | 37.6 | 34.3 | **35.6** |

| Squared error, all training days | Members' average | Ambiguity | Ensemble |
|---|---:|---:|---:|
| 5 MLPs | 4,058 | 449 | 3,609 |
| 5 MLPs + boosting | 4,162 | 782 | 3,380 |

![Validation error of each version and the part removed by disagreement](results/figures/ensemble.png)

**Hypotheses, fixed before the run**

1. *Averaging five MLPs lowers mean MAE by at least 2 bikes.* Met: the gain is 2.6.
2. *Adding boosting lowers MAE further in at least 4 of 5 windows.* Met, but one of the four is a tie (37.66 against 37.67), and in August–September the mix is slightly worse.

**Agreement with the paper.** Boosting makes the members' average error slightly higher, yet the ensemble is better on average, because disagreement grows from 449 to 782. In February–March and August–September its squared error is slightly higher than that of five MLPs. The clearest case is April–May: the MLP scores 48.7 and boosting 50.4, but their mix scores 40.3.

**Change in conditions.** With 25% of training days we expected averaging to help more. Networks did disagree more (ambiguity 654 against 449). The mix lowers MAE by 4.7 bikes, against 4.4 with all days, but by 9.9% against 11.0% in relative terms. The benefit holds, without clear evidence that it is larger.
