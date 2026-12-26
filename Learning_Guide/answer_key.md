# Answer Key

Try each item in [questions_and_challenges.md](questions_and_challenges.md) first. Where a number appears without a source, it was calculated from the models and data saved in this repo with the pinned package versions. Judgement questions have a model answer, not the only answer.

"Thin-Margin Earner" is `personas[2]`: PD 8.03%, Grade 3.

---

## Module 0: Orientation

- **Q0.1** Which applicants are more likely to have payment difficulty, and how well can a transparent model rank them? Outputs: a PD, a risk grade and an assessment path.
- **Q0.2** 01 turns raw data into bins and model-ready frames. 02 turns those into the scorecard. 03 builds a challenger on the same rows. 04 turns results into recommendations. 05 serves both models in an app.
- **Q0.3** `train_woe` and `test_woe`, `train_raw` and `test_raw` (all parquet), `binning_process.pkl`, `org_band_map.json`, `metadata.json` and `raw_metadata.json`. The app uses a copy of the pickle in `registry/`. `org_band_map.json` is only used by its tests.
- **Q0.4** Live: `pd_app/`, `config/`, `registry/` and `requirements.txt`. Everything else is development or reporting.
- **C0.1** `application_train.csv` → NB01 → WOE frames → NB02 → `registry/logreg_baseline_v1/` → `registry.score_all` → `risk_grade` → screen. A side branch runs raw frames → NB03 → `registry/lgbm_challenger_v1/`.
- **C0.2** `Model Defense Work/` is listed but isn't in the repo.
- **C0.3** The rerun after module 11 is the test: you should be able to name the function or config file behind every number.

## Module 1: Credit risk and the target

- **Q1.1** The client paid late by more than an undisclosed number of days on at least one early instalment. Basel's definition centres on 90+ days past due or being unlikely to pay, so this is a looser proxy.
- **Q1.2** 8.07%. A 10% segment sounds low but is about 1.24 times average risk. Without the base rate you can't tell.
- **Q1.3** It keeps the first model simple and matches what is known when someone applies. Bureau, repayment and previous application history would probably add signal.
- **Q1.4** Selection bias. The model learns from accepted applicants, so its PDs may not hold for people the lender would have declined. Reject inference tries to address this.
- **Q1.5** A PD supports pricing, limits, expected loss and any cut-off. A yes/no answer fixes one cut-off for everyone.
- **C1.1** Odds 0.0807 / 0.9193 = 0.0878. Log-odds = -2.43. The model's intercept is -2.434.
- **C1.2** 0.0803 × 0.45 × 500,000 ≈ 18,060. The project provides PD only: no LGD, EAD or margin.

## Module 2: Data quality and EDA

- **Q2.1** It's a disguised null, about 1,000 years, used mostly for pensioners and some unemployed applicants. It was recoded to missing, with a flag column. Left in, it would distort averages and ratios and look like a real employment length.
- **Q2.2** Being missing can itself predict risk. Filling with an average hides that and invents a value.
- **Q2.3** Mostly pensioners. The group defaults at 5.4%.
- **Q2.4** It has 58 levels, many too small for a stable default rate. Education has five.
- **Q2.5** Only the bin matters. An income of 1 million or 100 million lands in the same top bin, and a log keeps the order unchanged.
- **Q2.6** Low risk at both ends and high risk in the middle average out. Default rate by bin shows the shape.
- **Q2.7** `ANNUITY_CREDIT` is the regular repayment divided by the loan, a stand-in for term. `CREDIT_GOODS` is loan divided by purchase price, like LVR. NB01 suggests income is self-reported and noisy, which weakens any ratio using it. That is a hypothesis, not a tested result.
- **C2.1** `default_rate_by_bin` calls `mean_by_bin` with the target as `y`, percentage labels and risk colours. The mean of 0s and 1s is the share of 1s.
- **C2.2** `qcut` gives about 100 rows per bin. `cut` gives equal widths, so skewed data piles into a few bins.
- **C2.3** Car age: MAR, because it is explained by not owning a car. Bureau enquiries: possibly MNAR, since the missing group defaults at 10.3%. Social circle: close to MCAR. You can't prove a mechanism from the data alone.
- **C2.4** Your result is new, because the project never tested it. Compare its IV with 0.02 before arguing to include it.

## Module 3: Splits and leakage

- **Q3.1** Both use the target. If test outcomes shaped them, the test Gini would be flattering.
- **Q3.2** Each ratio uses only that applicant's own row and never the target.
- **Q3.3** It guarantees matching default rates. It doesn't guarantee that other features match.
- **Q3.4** It decides when to stop adding trees. Using test would tune the model to test.
- **Q3.5** Whether performance holds as the economy, applicants or lending policy change.
- **Q3.6** Every ID is unique, so each one "predicts" its own outcome perfectly. IV becomes huge and meaningless.
- **C3.1** It learns each type's default rate and count, then assigns a band. Types above 10% with at least 500 applicants stay separate. Unseen types get `8-10%`.
- **C3.2** 246,005 and 61,502 rows, 8.07% default in both, no shared index.
- **C3.3** Train Gini is about 0.29 and test about zero. The feature is pure noise: with roughly 49 rows per level, the rates memorised train outcomes.

## Module 4: Binning, WOE and IV

- **Q4.1** WOE = ln(% of all non-defaults in the bin / % of all defaults in the bin). Negative is riskier than average. Some textbooks flip the ratio, so always check.
- **Q4.2** IV = Σ (%non-default − %default) × WOE. The two parts always share a sign, so each product is zero or positive.
- **Q4.3** Under 0.02 not useful, 0.02 to 0.1 weak, 0.1 to 0.3 medium, 0.3 to 0.5 strong. Above 0.5 often means leakage or an ID-like field.
- **Q4.4** Gini on the raw value measures one-directional ranking. IV sees any difference between bins, including an inverted U.
- **Q4.5** Division by zero or the log of zero, giving infinite WOE. The small constant avoids a crash but creates an extreme WOE for a tiny bin, so merging bins is often better.
- **Q4.6** `rank_iv` uses simple quantile bins for a quick screen. `BinningProcess` finds optimised bins and can be saved and reused.
- **Q4.7** `binning_process.pkl`. Refitting would change the meaning of the inputs that the coefficients were trained on.
- **Q4.8** It handles missing values, outliers and curved relationships, and gives comparable scales. It loses detail within bins and creates jumps at the edges.
- **C4.1** Non-defaults 9,676 → 4.279%. Defaults 2,719 → 13.691%. WOE = ln(0.04279 / 0.13691) = **-1.163**. IV contribution = (0.04279 − 0.13691) × -1.163 = **0.109**.
- **C4.2** Check yourself: for `EXT_SOURCE_2` the riskiest bin is below 0.14 (21.9% default) and the safest is 0.73 and above (2.9%).
- **C4.3** `AMT_GOODS_PRICE` from 407,250 to 450,117 defaults at 13.7%. `ANNUITY_CREDIT` from 0.0466 to 0.0497 defaults at 14.7%. The NB01 statement is wrong: the highest ratio bin is the safest at 4.9%.
- **C4.4** WOE: A -0.811, B 0.245, C 1.695. IV = 0.821, labelled "check leakage". Here that comes from an artificial example, which shows the label is a prompt to investigate, not proof.
- **C4.5** {<6%}, {6-8%}, {8-10%}, {Self-employed, Trade: type 3, Security}, and {Agriculture, Construction, Restaurant, Industry: types 1 and 3, Transport: type 3, >10%}. Levels with similar default rates were joined.
- **C4.6** Expect some loss of IV, larger for `ANNUITY_CREDIT` because its pattern isn't monotonic. The gain is a rule you can explain.

## Module 5: Feature selection and collinearity

- **Q5.1** Added flags, ratios and `ORG_BAND` brought 122 columns to 129. Excluding 42 (IDs, target, gender, duplicates, parked families) left 87. The top 15 by IV were taken. `AMT_CREDIT` was dropped as a near-duplicate, leaving 14. `EMPLOYED_AGE` and `DAYS_BIRTH` were dropped in NB02, leaving 12.
- **Q5.2** One is calculated from the other, giving a WOE correlation of 0.95. `EMPLOYED_AGE` has the lower IV (0.092 against 0.116).
- **Q5.3** It catches overlap with a combination of features. A VIF of 5 means the others explain 80% of that feature.
- **Q5.4** Its coefficient was significantly positive, the wrong sign. VIF checks overlap, not direction.
- **Q5.5** It is a protected attribute. Other features, such as occupation, may still carry gender information.
- **Q5.6** Validation only: it checks that employment length is possible for that age.
- **C5.1** With 14: `DAYS_EMPLOYED` 16.36, `EMPLOYED_AGE` 16.10, all others below 2.3. Without `EMPLOYED_AGE`, `DAYS_EMPLOYED` falls to 1.59 and the highest is `NAME_INCOME_TYPE` at 2.01.
- **C5.2** 0.4930, 0.4930 and 0.4926. The drops cost almost nothing.
- **C5.3** Without `EXT_SOURCE_3`: 0.428, already below the 0.45 target. Without all three: 0.334. If a score provider changed or withdrew, the model would need rebuilding.

## Module 6: Logistic regression

- **Q6.1** PD = 1 / (1 + e^-z), where z = intercept + Σ (coefficient × WOE).
- **Q6.2** Safer bins have positive WOE, and safer should lower the PD.
- **Q6.3** When every WOE is zero, the model should predict about the base rate, and ln(0.0807 / 0.9193) = -2.43.
- **Q6.4** The features overlap, so they share the credit for the same signal.
- **Q6.5** `NAME_INCOME_TYPE` is +0.057 with a 95% interval from -0.030 to 0.145. That includes zero, so it isn't clearly wrong. The `DAYS_BIRTH` interval was entirely above zero.
- **Q6.6** scikit-learn gives the model that is saved and scored. statsmodels adds standard errors and intervals. Close agreement also shows the default penalty hardly matters.
- **Q6.7** An unpenalised intercept forces the totals to match on the training data. Individual risk bands could still be wrong.
- **Q6.8** There are plenty of defaults (19,860), and weighting would inflate every PD. Ranking barely changes.
- **C6.1** z = -2.4388, so PD = 0.0803.
- **C6.2** Up: `EXT_SOURCE_3` +0.149, `EXT_SOURCE_2` +0.115, `EXT_SOURCE_1` +0.079, occupation +0.051, organisation +0.050, employment +0.047. Down: education -0.236, `CREDIT_GOODS` -0.140, `ANNUITY_CREDIT` -0.088, goods price -0.014, income type -0.010, area -0.008.
- **C6.3** It rises from 8.03% to 8.25%, because the coefficient is slightly positive. Honest explanation: once the other features are known, income type adds nothing reliable. Removing it leaves test Gini at 0.4926, so dropping it is a reasonable proposal.
- **C6.4** Gini 0.4922 (barely moves), intercept -0.003, average PD on test 42% instead of 8%.
- **C6.5** WOE moves from -1.163 to +0.996. The log-odds change is -0.825 × 2.159 = -1.78, so the odds of default fall to about 0.17 of what they were, a sixfold difference.
- **C6.6** Factor = 20 / ln 2 = 28.85. Offset = 600 − 28.85 × ln 30 = 501.86. Score = offset + factor × ln((1 − PD) / PD). In persona order: 615, 587, 572, 553, 499.

## Module 7: Evaluation

- **Q7.1** Pick one defaulter and one non-defaulter at random: the model gives the defaulter the higher PD about 75% of the time (AUC 0.746). Gini rescales that so 0 is guessing and 1 is perfect.
- **Q7.2** Discrimination is ordering, calibration is whether the PD level is right. Halve every PD and the ranking is unchanged but the levels are wrong. Give everyone 8.07% and the average is right with no ranking at all.
- **Q7.3** The largest vertical gap between the cumulative PD curves of defaulters and non-defaulters. Here it is 0.362.
- **Q7.4** Predicting "no default" for everyone is already 91.9% accurate.
- **Q7.5** No. The gap is 0.003, well inside sampling noise.
- **Q7.6** Test Gini at least 0.45, train/test gap at most 0.02, no significantly wrong signs, no decile reversals. The sign rule was amended after the first fit. NB02 1.1c discloses this, but 3.3 says the rule was set before any results, so the two notes conflict.
- **Q7.7** With a reversal, a cut-off could approve a riskier group and decline a safer one.
- **Q7.8** Applicants without that score, about 20%. On all test rows, using its WOE with a Missing bin, the Gini is 0.315.
- **C7.1** AUC 0.7463, Gini 0.4926, KS 0.3620.
- **C7.2** Actual rates by decile: 1.45, 2.34, 3.11, 3.32, 4.57, 6.98, 8.07, 10.62, 14.18, 26.11 (%). Deciles 3 and 4 are barely separated.
- **C7.3** About 0.746, give or take 0.003.
- **C7.4** 91.95% against 91.93%. Only 79 of 61,502 applicants are flagged.
- **C7.5** Standard deviation about 0.007 and a 95% range of roughly 0.48 to 0.51, consistent with 0.008.
- **C7.6** The notes were written for an earlier fit. No pass/fail conclusion changes.

  | Section | Written note | Saved output |
  |---|---|---|
  | 2.1 VIF, 14 features | 12.89 and 12.14 | 16.36 and 16.10 |
  | 2.1 `DAYS_EMPLOYED` VIF after the drop | 1.13 | 1.59 |
  | 2.1 highest correlation | 0.94 | 0.95 |
  | 3.2 intercept | -2.4416 | -2.4342 |
  | 4.1 AUC and Gini | 0.7470 and 0.4941 | 0.7463 and 0.4926 |
  | 4.2 train Gini | 0.4912 | 0.4898 |
  | 4.3 decile 1 actual | 1.38% | 1.45% |
  | 4.3 decile 10 actual | 26.29% | 26.11% |
  | 4.3 smallest step, deciles 3 to 4 | 0.27 pp | 0.21 pp |

  The main README repeats the old 26.3%. Refitting with `DAYS_BIRTH` now gives +0.119 (95% interval 0.054 to 0.184), not +0.064, which makes the case for dropping it stronger.
- **C7.7** Inside a function, `dir()` lists local names only. `psu` is a module-level name, so the test is always false and the fallback hex colours are always used. Cosmetic, but a good example of a silent bug.

## Module 8: LightGBM

- **Q8.1** The errors left by the trees before it. For this loss, that is roughly actual outcome minus predicted PD.
- **Q8.2** Interactions, where one feature's effect depends on another, and finer curves within a WOE bin.
- **Q8.3** Trees find their own splits and handle missing values, so WOE would only remove detail.
- **Q8.4** Validation AUC. Training stops after 100 trees without improvement, so 5,000 is a ceiling that is never reached.
- **Q8.5** At 8% default, a 20-row leaf holds fewer than two defaults, so it would learn from chance. 300 rows holds about 24.
- **Q8.6** Categories are stored as codes. If the order changed, the same label would mean something else to the model.
- **Q8.7** The train/test gap: 0.065 against a limit of 0.06. `num_leaves` went from 31 to 20 and `min_child_samples` from 100 to 300. The gap fell to 0.054 and test Gini moved from 0.5216 to 0.5220.
- **Q8.8** How much each feature improved the fit overall. It doesn't show direction, effect on one applicant or causation.
- **C8.1** 143 trees. Shares: `EXT_SOURCE_3` 29%, `EXT_SOURCE_2` 26%, `ANNUITY_CREDIT` 12%, `EXT_SOURCE_1` 9%. The first fit was 30%, 25%, 11% and 9%, so the story is the same.
- **C8.2** Scorecard at 24 months: 11.3%, up from 9.2% at 18 and back to 8.0% at 30. The 24-month ratio (0.0480) falls inside the spike bin. LightGBM gives 7.3%, because it can limit the spike to applicants who resemble that loan product.
- **C8.3** External scores fall with no reversals. `DAYS_EMPLOYED` rises because values are negative (closer to zero means a newer job). `ANNUITY_CREDIT` has 6 reversals, `AMT_GOODS_PRICE` 5 and `CREDIT_GOODS` 3. A fair decision: acceptable for a benchmark, but add constraints before any wider use.
- **C8.4** Look for a statement such as "low score on both sources: x% default, n applicants".
- **C8.5** The scores already had no reversals in the direction check, so expect little change.

## Module 9: Champion vs challenger

- **Q9.1** The same 12 features, rows, test set and metrics, so the difference comes from the model. One caveat: LightGBM fitted on 80% of train, because it needed validation rows.
- **Q9.2** Under 0.008 is noise, 0.008 to 0.03 means keep the scorecard and review interactions, over 0.03 means rework. The uplift was 0.0294.
- **Q9.3** Little. 0.0006 is far smaller than the noise, so the honest label is "borderline", which is what NB03 uses.
- **Q9.4** Seeing test results can influence later choices. The refit settings followed a rule about the gap, not test Gini, so the risk is small, but a validator would want to know.
- **Q9.5** Both models face the same easy and hard applicants, so much of the noise cancels.
- **Q9.6** When the gain is worth more than the added cost of explanation, monitoring and governance, and individual decisions can still be explained.
- **C9.1** For: simple, stable (gap 0.003), explainable, meets every criterion. Against: about 0.03 Gini on a large book may be worth real money, and the scorecard has visible spikes.
- **C9.2** Scorecard then LightGBM: 1.9% / 2.2%, 4.9% / 4.5%, 8.0% / 7.0%, 14.6% / 12.3%, 52.3% / 38.1%. The gap is widest for the riskiest, but every grade matches.
- **C9.3** The share above 0.03 should be substantial, near half, because the estimate sits almost on the edge. The useful finding is whether the whole interval is above 0.

## Module 10: Risk grades and cut-offs

- **Q10.1** Under 3%, 3 to 6%, 6 to 10%, 10 to 18%, 18% and above. Exactly 3% is Grade 2, because lower bounds are included.
- **Q10.2** A grade then means the same risk over time and across models. Equal-sized groups shift whenever the applicant mix does.
- **Q10.3** 88.9% are still approved, the default rate falls from 8.6% to 6.4%, and 34% of defaults are avoided.
- **Q10.4** There is no loss or margin data, so it can show the trade-off but not the profit.
- **Q10.5** It was a policy decision, because their scores would lean on Missing bins dominated by pensioners. They were still in the training data, so PDs for everyone else may be slightly understated.
- **Q10.6** 8.07%: all applicants. 8.67%: in-policy train. 8.6%: in-policy test, calculated from the grade shares.
- **C10.1**

  | Keep grades | Approval | Default rate | Defaults avoided |
  |---|---:|---:|---:|
  | 1 to 5 | 100% | 8.6% | 0% |
  | 1 to 4 | 88.9% | 6.4% | 34% |
  | 1 to 3 | 70.0% | 4.6% | 63% |
  | 1 to 2 | 48.2% | 3.0% | 83% |
  | 1 | 21.0% | 1.9% | 95% |

- **C10.2** Approve while (1 − PD) × 8% exceeds PD × 45%, so PD below 0.08 / 0.53 = 15.1%. Grades 1 to 3 pass. Grade 4 averages 13.3%, so it is profitable on average, but its upper end is not.
- **C10.3** To Grade 2: raise the credit band to Good (3.5%). To Grade 4: a 24-month term (11.3%), a purchase price of 400,000 (11.6%) or Year 12 education (10.5%). Term and deposit can be changed at application. Credit history takes time.

## Module 11: App code path

- **Q11.1** `ss.validate` → `ss.engineer` → `registry.score_all` → `scorecard.score` (`load_model`, `check_columns`, `to_woe`, `predict_proba`), then the same for LightGBM → `ss.risk_grade` → `theme.result_panel`.
- **Q11.2** `app.py` page and flow. `shared_stage.py` rules and engineering. `registry.py` finds and runs models. `scorecard.py` and `lgbm_adapter.py` score one model each. `theme.py` looks.
- **Q11.3** Validation problems are normal and the user needs to see all of them. Reaching `engineer` with an out-of-policy applicant is a programming mistake.
- **Q11.4** `app.py` shows a friendly message. `engineer` guards every other caller, such as a deck or a test.
- **Q11.5** `st.form` holds changes until submit. `st.stop` ends the run early, so nothing below it executes.
- **Q11.6** It gives missing values the WOE measured for missing applicants. Without it they score 0, meaning average risk. For `EXT_SOURCE_1` that is 0 instead of -0.058.
- **Q11.7** One band is applied to all three scores. Real scores differ, so the app exaggerates how strongly good or bad they are together.
- **Q11.8** It assumes 14% a year, calculates a monthly repayment with the annuity formula and divides by the loan. The rate was chosen to keep every term within the range seen in training.
- **C11.1** Row: scores 0.345, 0.417 and 0.393, employment -1,461 days, `ANNUITY_CREDIT` 0.0342, `CREDIT_GOODS` 0.9615, band `8-10%`. PD 0.0803, Grade 3.
- **C11.2** Rate: `loan_terms.json`. Term of 72: `loan_terms.json` (`max`), but check that the ratio stays inside the training range, because 60 months is already near the minimum. Grade label: `risk_grades.json`. Colours: `theme.py` and `.streamlit/config.toml`. Block an income type: `employment_rules.json`.
- **C11.3** `page_title` in `app.py`: "Diffuculty".
- **C11.4** 10.2% (Grade 4) against 8.0% (Grade 3). 450,000 falls in the spike bin that ends at 450,117. Two nearly identical applicants get different grades because of one historical loan product, which is hard to justify.
- **C11.5** The formula becomes 0 / 0. When the rate is 0, return `loan_amount / term_months`.
- **C11.6** Each adapter's `score` calls `load_model`. Put a cached loader, keyed on the model folder, on the app side so the adapters stay free of Streamlit.

## Module 12: Registry, saved models and deployment

- **Q12.1** `list_models` finds every `registry/*/metadata.json`. The `role` field decides, and sorting puts the champion first.
- **Q12.2** A function `score(row, model_dir)` returning `model`, `version`, `pd`, `features_used` and `test_gini`.
- **Q12.3** It imports a module whose name is only known at run time, as text from the metadata.
- **Q12.4** One broken model doesn't take down the page. The cost is a lost traceback: you see only the error type and message.
- **Q12.5** Saved objects depend on the library's internals. `binning_process.pkl` came from optbinning 1.0.x and version 1.1.0 can't use it.
- **Q12.6** Loading a pickle can run any code hidden in it. joblib files carry the same risk.
- **Q12.7** The right-hand side wins, so the adapter's value replaces the one in `base`.
- **C12.1** With the challenger gone, you get one result. A bad model file gives an `error` entry and the page survives. Missing `version` raises `KeyError`, because `list_models` runs outside the `try`. One bad metadata file therefore stops every model.
- **C12.2** Put `dummy_adapter.py` in `pd_app/` and a folder with `metadata.json` in `registry/`, with `"adapter": "dummy_adapter"` and `"role": "challenger"`.
- **C12.3** `model_dir = Path(model_dir)`. Without it, `/` between two strings raises `TypeError`.

## Module 13: Testing

- **Q13.1** The live app preparing inputs differently from training. The WOE and PD parity tests guard against it.
- **Q13.2** Floating-point results vary slightly between builds. Real binning errors are 0.01 or more, so the tolerance hides nothing important.
- **Q13.3** Ten checks from one test. The values either side of each boundary matter most.
- **Q13.4** Both come from the same saved model and category levels: one scored in a batch, one row by row. If the wrong model or levels had been saved, both would agree and the test would pass. Comparing with predictions exported from NB03 would close the gap. The README's "every model" claim is therefore a little strong.
- **Q13.5** Tests show the code does what was intended. They don't show that the target, data or policy is right.
- **C13.1** 17 pass, 1 fails and 5 error. All six need `train_raw.parquet` or `test_raw.parquet`, which aren't in the repo.
- **C13.2** Changing Grade 1's `pd_max` alone breaks the no-gaps test, and boundary tests if a tested value moves or falls into the gap.
- **C13.3** It passes today for all five. Loop with `parametrize` over `personas.json`.
- **C13.4** Both score it without complaint. The scorecard gives it WOE 0 (7.7%), and LightGBM treats it as missing (6.6%). An unknown category is worth at least a warning.
- **C13.5** `pytest.mark.skipif(not path.exists(), reason=...)`, or `pytest.skip` in the fixture. `test_org_options_match_band_map` reads its file directly, so it needs its own check.

## Module 14: Shared library, notebooks and decks

- **Q14.1** It walks up from the working directory until it finds a folder containing `lib/`, then adds that to `sys.path`.
- **Q14.2** `histogram_per_group`, `frequency_per_group`, `plot_woe`, `woe_table`, `iv`, `iv_band` and `rank_iv`.
- **Q14.3** `quality.py` and `stats.py`.
- **Q14.4** `credit_utils/woe.py` first, then the metric section of `evaluate_model` and the binning in `credit_utils/eda.py`.
- **Q14.5** Setup cells load the saved models and JSON files, and slides insert calculated values. Text typed by hand can still go stale.
- **C14.1** For example, `PAL.primary` → `deck_style()` in `deck_utils.py` → `PALETTES` in `brand_palettes.py`.
- **C14.2** The three notebooks and four decks. It is needed to find `lib/`, so it can't be imported from there first. Installing `lib` as a package would remove the copies.
- **C14.3** Use `scipy.stats.chi2_contingency` on `pd.crosstab`. With this many rows almost everything is significant, so return an effect size such as Cramér's V too.

## Module 15: Limitations, fairness and monitoring

- **Q15.1** One defensible order: proxy target, no out-of-time test, reliance on external scores, no gender proxy check, accepted applicants only. The risk spikes are a close sixth.
- **Q15.2** A permitted feature that stands in for a protected one. Start with occupation, organisation band and income type.
- **Q15.3** Immediately: PSI on scores and features, missing rates, grade mix, overrides. Later, once outcomes arrive: Gini, KS and actual against predicted by grade.
- **Q15.4** No calibration step was applied. Logistic regression trained on the natural default rate tends to come out close anyway. That is a finding on this test set, not a guarantee.
- **Q15.5** Falling Gini, broken rank ordering or a changed population or product. If ranking holds and only the level has moved, recalibrate.
- **C15.1** About 0.0001. The split is random from one period, so the groups match by design. It says nothing about later applicants.
- **C15.2** Lowering WOE by 0.5 for a random half gives a PSI around 0.04, Gini around 0.48 and average PD 9.7% instead of 8.0%. PSI stays under the common 0.1 alert level even though PDs moved a lot.
- **C15.3** Judge three things: how well the features predict gender, whether average PDs differ, and whether PDs match actual rates within each group. NB01 reports actual default rates of 7.0% for women and 10.1% for men.
- **C15.4** Good plans name an owner and an action for each threshold.

## Capstones

1. You're ready when you can name the file at every step and explain one weakness without prompting.
2. Use the C7.6 table and the intervals in the NB02 3.3 output. Then correct the 26.3% in the main README.
3. Contributions in C6.2 are measured against WOE 0, roughly the average applicant. Comparing with the best bin instead gives different reasons. State which you use, and take care explaining income type.
4. Success is a smooth term curve with a small Gini cost. Give the new version its own registry folder and metadata.
5. A strong review separates what must be fixed, what should be fixed and what to monitor, with evidence for each.
