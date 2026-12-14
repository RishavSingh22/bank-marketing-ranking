# Bank marketing: whom should the bank phone first?

Question: using only what a bank knows **before** the first call, can we rank customers so a call team phones the likelier subscribers first? And how much of a model's apparent skill is real once you test it the way it would be used, on a later period?

Data: phone marketing campaigns of one Portuguese bank, 2008-2010 (UCI Bank Marketing, `bank-additional-full.csv`).

Live app: https://bank-marketing-ranking.onrender.com/ (free instance, so the first load can take about a minute)

## Screenshots

![Result page](docs/screenshots/app-result.png)

![Model comparison](docs/screenshots/app-comparison.png)

![Ranking and call budget](docs/screenshots/app-ranking.png)

![What the model uses](docs/screenshots/app-model-uses.png)

![Score a made-up customer](docs/screenshots/app-score-customer.png)

![Limits](docs/screenshots/app-limits.png)

## Result in plain words

Everything below is measured on a **locked test block**: the last 20% of the rows (8,236 customers, in time order). It was scored once, at the end, after the model and all settings were frozen.

| Measure (test block) | Logistic regression | Random pick |
|---|---|---|
| ROC-AUC | 0.693 (95% interval 0.679 to 0.705) | 0.5 |
| Share of subscribers found by phoning the top 20% | 39.5% (38.2% to 41.0%) | 20% |
| Subscribers among the top 20% called | 61.0% | 30.8% |
| Average predicted probability vs real yes rate | 0.143 vs 0.308 | - |

- **The ranking works, and the probabilities do not.** Phoning the top 20% reached about 2x as many subscribers as a random 20%. The model's probabilities ran about 2x too low, so use its ranks, not its numbers.
- **The signal is mostly one thing: earlier-campaign history.** Among customers with an earlier-campaign outcome, AUC was 0.757. Among customers without one it was 0.591. A hand-written rule on that single column (earlier success first, then none, then earlier failure) scored AUC 0.641, so the model's gain over the rule is modest. I did not run a paired test on that gap.
- **The test period is very different from the development period.** Customers with an earlier-campaign outcome were 6.9% of development rows and 40.7% of test rows, and the yes rate went from 6.4% to 30.8%. The cause is unknown. Part of the higher test AUC (0.693, against 0.597 on the validation block) may come from this different mix, so the two numbers should not be compared directly.
- **Whether ranking pays depends on costs that are not in the data.** See "Does ranking pay?" below.

## How it was tested

- The file is ordered by date but has **no date column**, so rows were split **by position**, not shuffled: first 60% train, next 20% validation, last 20% locked test. After the choices were made, the final model was refit on train + validation (32,940 rows) and scored once on the test block.
- 12 exact duplicate rows were removed (0.03%).
- The `unknown` label was kept as its own category.
- Left out on purpose: call `duration` (only known after the call), `campaign` (the final count includes the call you are about to make), the five economy columns, and `month` / `day_of_week`. Reasons below.
- Features used: age, job, marital status, education, credit in default, housing loan, personal loan, contact type, and three earlier-campaign columns (`poutcome`, `previous`, and a flag `was_contacted_before` = `pdays` is not 999).

## What happened along the way

1. **Call duration is a leak.** Adding it lifts validation AUC from 0.597 to 0.805, and on the test block from 0.693 to 0.823. The data authors say to discard it for a realistic model, because it is only known after the call. It is shown only as a benchmark.
2. **The economy columns broke the model.** With them, validation AUC fell to 0.482 (a coin flip is 0.5), while a shuffled five-fold split gave 0.654. Adding them, together with campaign, month and weekday, to the duration model took AUC from 0.805 to 0.595 on the time split, but 0.945 on the shuffled split. A shuffled split lets the model see the period it is tested on and flatters it. 99.9% of the later rows (validation and test together) had euribor values outside the training range; I did not verify that this is the cause. The data authors report these columns help under their own evaluation. Under a train-early, test-later setup with a linear model, they hurt.
3. **A result that looked good and was rejected: month.** Adding `month` raised validation AUC from 0.597 to 0.669. But 33% of validation rows were in months never seen in training (their yes rate was 20.7%, against 6.3% for seen months), and the one-hot encoder gives unseen months all-zero columns. On rows with seen months, adding month made the model worse (0.589 to 0.528), and the model scored unseen-month rows higher on average (0.093 against 0.051). The gain came from separating the two groups, not from ranking customers. Month and weekday were dropped. The data starts in May 2008, so it also cannot separate "season" from "later in the campaign".
4. **Tuning gave no usable signal.** Forward-in-time folds inside the training block (4 folds) put every model between 0.47 and 0.51 AUC. In those folds there was almost no earlier-campaign history, so the models could not use the one column that carried signal. All models were therefore kept at fixed placeholder settings and the simplest model was chosen by a rule fixed in advance: when models tie, take the one that can be explained.
5. **Corrections I made on the way.** I first read `was_contacted_before` as "previously contacted". The crosstab shows it is almost the same as "earlier success" (168 of its 174 ones in development, 1,205 of 1,341 in test), while 2,101 of the 2,107 earlier-failure rows in development have `pdays` = 999. I don't know why the two columns disagree and did not guess.
6. **My written prediction, checked.** I predicted a test AUC between 0.50 and 0.68. It came in at 0.693, so the prediction missed. I also predicted the test yes rate would be around 30% (I had seen it earlier) and that probabilities would be far too low. Both were right.

## Model comparison (locked test block)

Five model types, all at placeholder settings. A paired bootstrap over test rows gives the difference in AUC.

| Model | ROC-AUC | Top-20% capture | Logistic regression minus this model (95% interval) |
|---|---|---|---|
| Logistic regression | 0.693 | 39.5% | - (chosen) |
| Random forest | 0.693 | 39.0% | -0.007 to +0.008 (tie) |
| KNN (k=100) | 0.685 | 40.8% | -0.000 to +0.017 (tie or marginally better) |
| Decision tree (depth 5) | 0.668 | 36.7% | +0.016 to +0.035 |
| SVM (rbf) | 0.626 | 37.1% | +0.054 to +0.080 |

The intervals cover row sampling only, not drift or variation from fitting the model.

## Does ranking pay? (assumptions are invented)

One call costs 1 unit; one subscription is worth 5, 10 or 20 units. **These ratios are illustrative, not bank figures.** Profit per 1,000 customers on the test block:

| Value of a subscription | Call everyone | Model's top 20% | Random 20% |
|---|---|---|---|
| 5 | 541 | 410 | 108 |
| 10 | 2,083 | 1,019 | 417 |
| 20 | 5,166 | 2,238 | 1,033 |

With a 30.8% yes rate, every customer is worth calling at all three ratios (break-even is about 3.2), so calling everyone wins. The ranking helps when the team can only phone a limited share of the list: at a 20% budget the model gets 2.4x to 3.8x the profit of a random 20% in this table. A cutoff such as "call if score is at least 1 / value" never beat calling everyone, because the scores run too low. With the real costs of a bank, the picture would change.

## What the model uses

- Permutation importance on the test block: the history columns together matter most (`was_contacted_before` alone drops AUC by 0.079 when shuffled), then job (0.024), contact type (0.014), credit in default (0.007) and education (0.004). Age, marital status, housing loan and personal loan are about zero. The three history columns overlap, so shuffling one understates the group.
- For a made-up baseline customer (age 40, admin, married, university degree, cellular, no earlier campaign), the model's score changes like this: earlier success x4.6, earlier failure x0.74, telephone x0.55, default unknown x0.69, student x2.3, retired x2.0, age 25 or 65 about x1.0. These describe the model, not customers. Student and retired are small groups in the development data (347 and 989 rows).
- Telephone vs cellular is mixed up with the period, because early 2008 was mostly telephone.
- Housemaid and unemployed customers get lower scores, but their test yes rates (37.2% and 38.1%) were above the test average (30.8%), so the data does not support scoring them lower.

## Limits

- One Portuguese bank, 2008-2010 (a financial crisis), and **one** test window.
- No date column and no customer ID. Periods come from row order and months. The same person may appear in both development and test, and this cannot be checked.
- The population shifted between development and test (see above), and the cause is unknown.
- Without earlier-campaign history, the model ranks only weakly (AUC 0.59). A new customer base has no such history.
- Probabilities are miscalibrated under this drift. A cutoff learned on old data would have been wrong.
- Associations in this data, not causes.
- The test block was scored once. I saw its yes rate (about 31%) before the final run, and an early time check printed summary statistics (yes rate, economy-column ranges) for the later rows, which include it. No model was fit or scored on it before the final run.
- The page-2 comparison table in the app was typed in from the output of `src/11_final_test.py`.

## Must not be used for

- Credit, loan, pricing, eligibility, or any decision about service to a person.
- Excluding people from offers on the basis of age, job, marital status or education without a fairness review.
- Another bank, country or period without re-validating it.
- Scoring real customers through the demo app.

## Reproduce it

Python 3.12. From the project folder, in PowerShell:

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

1. Download `bank-additional.zip` from the UCI page below, and put `bank-additional-full.csv` in `data\raw\`. The raw data is not in this repo.
2. `src\01_inspect.py` to `src\10_business_layer.py` are the investigation trail (checks, leakage test, month check, tuning, development-window business layer). They use only the development rows.
3. `src\11_final_test.py` scores the locked block once and writes `models\final_lr.joblib` and the files in `outputs\`.
4. `src\12_explain.py`, `src\13_level_table.py` and `src\14_scenarios.py` describe the frozen model and write more files into `outputs\`.
5. The app reads only `models\` and `outputs\`:

```
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

## Data and citation

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0). Dataset page: https://archive.ics.uci.edu/dataset/222/bank+marketing

Paper: S. Moro, P. Cortez and P. Rita. A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems, 2014. https://doi.org/10.1016/j.dss.2014.03.001

## How this was built

I built this with guidance from an AI assistant and ran and checked every step myself.
