# Questions and Challenges

Read [README.md](README.md) first for the running order, setup snippet and Copilot prompts. Answers are in [answer_key.md](answer_key.md) under the same numbers.

⭐ = core. **[raw data]** = needs the Kaggle data. "NB01 5.1" means notebook 01, section 5.1.

| Short name | File |
|---|---|
| NB01 | `01_Default_Rate_Driver_Scan_EDA/default_rate_driver_scan_notebook.ipynb` |
| NB02 | `02_PD_Model_Development/pd_model_development_notebook.ipynb` |
| NB03 | `03_Challenger_Model_LightGBM/challenger_model_lightgbm_notebook.ipynb` |
| `pd_app/`, `config/`, `registry/`, `tests/` | Folders inside `05_Applicant_PD_Dashboard/` |

---

## Module 0: Orientation

**Where to look:** main `README.md`, `PD_Model_Project_Outline.md`, the top-level folders.

**Concepts:** end-to-end model pipeline · artefact (a saved output another stage uses) · champion and challenger · training vs scoring · Explanation / Observation / Decision notes

**Questions**

- ⭐ Q0.1 What business question does the project answer, and what are its three outputs?
- ⭐ Q0.2 What does each numbered folder take in and hand on?
- Q0.3 Which files does NB01 create that NB02, NB03 and the app depend on?
- Q0.4 Which parts of the repo run when someone uses the live app, and which only ran during development?

**Challenges**

- ⭐ C0.1 Draw the pipeline on one page, from `application_train.csv` to a grade on screen. Label each arrow with the file that carries the data.
- C0.2 Compare the project structure in the main README with the actual folders. Find the entry that doesn't exist.
- C0.3 Run the app and score one applicant. Write down every number on screen that you can't yet explain, and come back to the list after module 11.

---

## Module 1: Credit risk and the target

**Where to look:** NB02 1.1, main README sections 2 and 11, outline stage 0.

**Concepts:** probability of default (PD) · loss given default (LGD) · exposure at default (EAD) · expected loss · days past due and the 90+ DPD definition · observation and performance windows · application vs behavioural scorecards · base rate · odds and log-odds · reject inference

**Questions**

- ⭐ Q1.1 What does `TARGET = 1` mean here, and why is it not a Basel default?
- ⭐ Q1.2 What is the base rate, and why must every segment's default rate be read against it?
- Q1.3 Why does the project use application-time data only? What would the behavioural tables add?
- Q1.4 The training data holds only applicants who were given a loan. What bias could that create?
- Q1.5 Why is a PD more useful to a lender than a yes/no prediction?

**Challenges**

- ⭐ C1.1 Convert the 8.07% base rate to odds and log-odds by hand. Find the number in NB02 3.2 that it nearly matches.
- C1.2 Take a 500,000 loan, a PD of 8.03% and an assumed LGD of 45%. Calculate the expected loss, treating the whole loan as EAD. Which inputs does this project not provide?

---

## Module 2: Data quality and EDA

**Where to look:** NB01 sections 1 to 4, `lib/credit_utils/eda.py`.

**Concepts:** class imbalance · continuous, discrete, nominal, ordinal and binary data · sentinel values · MCAR, MAR and MNAR missingness · block-wise missingness and nullity correlation · cardinality and sparse levels · skew and outliers · univariate vs bivariate analysis · quantile vs equal-width bins · ECDF · engineered ratios

**Questions**

- ⭐ Q2.1 What does `DAYS_EMPLOYED = 365243` mean, what was done with it, and what would go wrong if it were left in?
- ⭐ Q2.2 Why is "missing" kept as its own group instead of filled with the average?
- Q2.3 The missing group in `DAYS_EMPLOYED` is lower risk than average. Who is in it?
- Q2.4 Why did `ORGANIZATION_TYPE` need grouping when `NAME_EDUCATION_TYPE` barely did?
- Q2.5 Why are log transforms and outlier trimming unnecessary for the scorecard?
- Q2.6 Loan amounts show an inverted U against default. Why does comparing averages for defaulters and non-defaulters hide it?
- ⭐ Q2.7 What do `ANNUITY_CREDIT` and `CREDIT_GOODS` measure? Why did the income ratios `DTI` and `CREDIT_INCOME` disappoint?

**Challenges**

- ⭐ C2.1 Read the signature of `mean_by_bin` in `eda.py`, then `default_rate_by_bin`. Explain how the second reuses the first, and why the average of a 0/1 column is a rate.
- C2.2 Build a 1,000-row DataFrame with a skewed feature. Compare the row counts from `pd.cut` and `pd.qcut` with 10 bins.
- C2.3 Classify these as MCAR, MAR or MNAR and argue your case: car age, bureau enquiries, social circle.
- C2.4 **[raw data]** Test the idea NB01 parked: build a flag for missing bureau enquiries and calculate its IV on train.

---

## Module 3: Splits and leakage

**Where to look:** NB01 5.1, NB02 1.2, NB03 1.2 and 2.2.

**Concepts:** train, validation and test sets · stratification · random seed · target leakage · fitting vs transforming · supervised grouping · out-of-sample vs out-of-time · cross-validation

**Questions**

- ⭐ Q3.1 Why are bins and `ORG_BAND` learned from train only?
- ⭐ Q3.2 The engineered ratios were calculated on the full data. Why is that not leakage?
- Q3.3 What does stratifying on `TARGET` guarantee, and what doesn't it?
- Q3.4 NB03 has a third split, validation. What is it for, and why not use test?
- Q3.5 What can't a random split tell you that an out-of-time sample could?
- Q3.6 Why is an ID column dangerous in an IV ranking?

**Challenges**

- ⭐ C3.1 Follow `fit_org_bands` in NB01 5.1. List what it learns from train, and say what happens to an organisation type that train never saw.
- C3.2 Using the frames from the setup snippet, confirm the row counts, default rates and that no row index appears in both train and test.
- C3.3 Create a feature of random categories with 5,000 levels. Replace each level with its train default rate, then compare its Gini on train and test. Explain the gap.

---

## Module 4: Binning, WOE and IV

**Where to look:** NB01 5.2 to 5.5, `lib/credit_utils/woe.py`, `01_Default_Rate_Driver_Scan_EDA/iv_screen.csv`.

**Concepts:** binning · Weight of Evidence (WOE) · Information Value (IV) and its bands · monotonic trend · optimal binning · Missing and Special bins · minimum bin size · zero-count bins · what binning loses

**Questions**

- ⭐ Q4.1 Write the WOE formula used here. Does a negative WOE mean riskier or safer?
- ⭐ Q4.2 How does IV combine the bins into one number, and why can it never be negative?
- ⭐ Q4.3 What are the usual IV bands, and why is a value above 0.5 a warning?
- Q4.4 Why can a feature have a useful IV but a low Gini when used raw?
- Q4.5 `woe.py` uses 1e-6 for empty bins. What breaks without it, and what is the drawback?
- Q4.6 What is the difference between `rank_iv` in `lib/` and the `BinningProcess` that built the real model inputs?
- Q4.7 Which file holds the fitted bin edges, and why must the app never refit them?
- Q4.8 What does WOE encoding buy a logistic regression? What does it give up?

**Challenges**

- ⭐ C4.1 The lowest `EXT_SOURCE_3` bin has 12,395 train applicants and 2,719 defaults. Train has 226,145 non-defaults and 19,860 defaults. Calculate the bin's WOE and IV contribution by hand.
- ⭐ C4.2 Print the table for each feature with `bp.get_binned_variable("EXT_SOURCE_3").binning_table.build()`. Find the riskiest and safest bin of every feature.
- ⭐ C4.3 Find the risk spikes in `AMT_GOODS_PRICE` and `ANNUITY_CREDIT`. NB01 section 6 says default risk rises with `ANNUITY_CREDIT`. Does the table agree?
- C4.4 Write your own `woe_table` without looking, for this data: groups A, B and C with 100 rows each and 20, 8 and 2 defaults. Compare with `credit_utils.woe.woe_table`.
- C4.5 `ORG_BAND` has 13 levels but the model uses 5 bins. List which levels were merged, and suggest why.
- C4.6 **[raw data]** Refit `EXT_SOURCE_3` and `ANNUITY_CREDIT` with `OptimalBinning(monotonic_trend="auto_asc_desc")` and measure the IV given up.

---

## Module 5: Feature selection and collinearity

**Where to look:** NB01 5.3 and 5.4, NB02 section 2.

**Concepts:** IV screening · correlation · multicollinearity · variance inflation factor (VIF) · unstable coefficients · protected attributes · proxy variables · parsimony

**Questions**

- ⭐ Q5.1 Trace the numbers: 122 columns, 87 candidates, 15, 14, then 12. What removed features at each step?
- ⭐ Q5.2 Why were `EMPLOYED_AGE` and `DAYS_EMPLOYED` almost interchangeable, and why was `EMPLOYED_AGE` the one dropped?
- Q5.3 What does VIF catch that pairwise correlation misses? What does a VIF of 5 mean?
- Q5.4 `DAYS_BIRTH` passed the VIF check. Why was it still dropped?
- Q5.5 Why was gender excluded, and why doesn't that settle the fairness question?
- Q5.6 Age is not in the model, so why does the app ask for a date of birth?

**Challenges**

- ⭐ C5.1 Recreate the VIF table for all 14 features in `inputs/metadata.json`, then again without `EMPLOYED_AGE`.
- ⭐ C5.2 Refit the model with 14, 13 and 12 features and compare test Gini. What did the two drops cost?
- C5.3 Remove `EXT_SOURCE_3` only, then all three external scores. Predict both Ginis first. What does this say about vendor dependence?

---

## Module 6: Logistic regression

**Where to look:** NB02 section 3, `pd_app/scorecard.py`.

**Concepts:** sigmoid function · linear in log-odds · intercept and coefficients · maximum likelihood and log loss · L2 regularisation and `C` · solver and convergence · standard errors, confidence intervals and p-values · class weighting · scorecard scaling (base score, base odds, PDO)

**Questions**

- ⭐ Q6.1 Write the equation that turns 12 WOE values into a PD.
- ⭐ Q6.2 Why should every coefficient be negative in this setup?
- Q6.3 Why is the intercept close to -2.43?
- Q6.4 With one WOE feature the coefficient would be about -1. Why are these coefficients smaller in size?
- ⭐ Q6.5 `NAME_INCOME_TYPE` has a positive coefficient. Why did it stay when `DAYS_BIRTH` went?
- Q6.6 Why fit in both scikit-learn and statsmodels?
- Q6.7 Why does the average predicted PD on train match the default rate almost exactly, and why is that not proof of good calibration?
- ⭐ Q6.8 Why weren't the classes weighted, despite only 8% defaults?

**Challenges**

- ⭐ C6.1 Score the Thin-Margin Earner by hand: build the row with `ss.engineer(form)`, get WOE with `scorecard.to_woe`, multiply by the coefficients, add the intercept and apply the sigmoid. Match `scorecard.score`.
- ⭐ C6.2 Rank that applicant's 12 contributions. Which push the PD up, and which down?
- C6.3 Change only income type to `State servant`, a safer group. Which way does the PD move, and why? How would you explain that to a credit manager?
- C6.4 Refit with `class_weight="balanced"`. Compare Gini, intercept and average PD.
- C6.5 Going from the worst to the best `EXT_SOURCE_3` bin, by what factor do the odds of default change?
- C6.6 Turn PDs into points: 600 points at good:bad odds of 30:1, with 20 points to double the odds. Score all five personas.

---

## Module 7: Evaluation

**Where to look:** NB02 section 4, `lib/evaluation_utils.py`.

**Concepts:** ROC curve and AUC · Gini · Kolmogorov-Smirnov (KS) · confusion matrix, precision, recall and F1 · threshold choice · decile analysis and rank ordering · calibration · overfitting gap · sampling noise, standard error and bootstrap · setting criteria before fitting

**Questions**

- ⭐ Q7.1 Explain a Gini of 0.49 to a lending manager. What does it say about a random defaulter and non-defaulter?
- ⭐ Q7.2 What is the difference between discrimination and calibration? Give a model that is good at one and bad at the other.
- Q7.3 What is KS, in terms of two cumulative curves?
- ⭐ Q7.4 Why is accuracy useless here?
- Q7.5 Test Gini is slightly higher than train Gini. Is that a problem?
- Q7.6 What were the four success criteria in NB02 1.1, and was each really fixed before fitting?
- Q7.7 Why does rank ordering matter to a cut-off policy?
- Q7.8 NB01 quotes a Gini of 0.36 for `EXT_SOURCE_3` alone. Which applicants does that leave out?

**Challenges**

- ⭐ C7.1 Recalculate test AUC, Gini and KS from the setup snippet.
- ⭐ C7.2 Build the decile table: count, average PD and actual default rate. Which neighbouring deciles are barely separated?
- C7.3 Calculate AUC without scikit-learn: sample 100,000 pairs of one defaulter and one non-defaulter, and count how often the defaulter has the higher PD.
- C7.4 Compare accuracy at a 0.5 threshold with a model that predicts "no default" for everyone. How many applicants does 0.5 flag?
- C7.5 Bootstrap the test Gini 200 times. How does the spread compare with the 0.008 noise figure in NB03 1.1a?
- ⭐ C7.6 Audit NB02: compare the written notes in 2.1, 3.2, 4.1 and 4.3 with the cell outputs above them. List every number that disagrees. Does any conclusion change?
- C7.7 In `evaluate_model`, find the lines with `'psu' in dir()`. What does `dir()` return inside a function, and so which colours are always used?

---

## Module 8: LightGBM

**Where to look:** NB03 sections 2, 3 and 4.2, `pd_app/lgbm_adapter.py`.

**Concepts:** decision tree and splits · bagging vs boosting · gradient boosting · leaf-wise growth · `learning_rate`, `n_estimators`, `num_leaves`, `min_child_samples` · early stopping · native categoricals and missing values · interactions · gain importance · partial dependence and SHAP · monotone constraints

**Questions**

- ⭐ Q8.1 In your own words, what does each new tree learn from?
- ⭐ Q8.2 What can LightGBM capture that the scorecard can't?
- Q8.3 Why does it take raw features instead of WOE?
- ⭐ Q8.4 What does early stopping watch, and why is `n_estimators=5000` harmless?
- Q8.5 Why raise `min_child_samples` when defaults are rare?
- Q8.6 Why must the category levels be saved with the model?
- ⭐ Q8.7 The first fit failed one criterion. Which, what was changed, and how did the results move?
- Q8.8 What does gain importance tell you, and what doesn't it?

**Challenges**

- ⭐ C8.1 Load the saved model with `lgbm_adapter.load_model()`. Print the number of trees and the gain share by feature. NB03 3.3 reports the first fit, so compare the two.
- C8.2 Use `form | {"term_months": n}` to score terms of 12 to 60 months in steps of 6 with both models (`registry.score_all`). Plot the two lines and explain the 24-month difference.
- C8.3 The Observation and Decision notes in NB03 3.3 are still blank. Write them from the saved direction table.
- C8.4 Explain a tree by hand: fit a depth-2 `DecisionTreeClassifier` on two WOE columns, print it with `export_text` and describe each leaf in credit terms.
- C8.5 **[raw data]** Refit with monotone constraints on the three external scores and compare test Gini.

---

## Module 9: Champion vs challenger

**Where to look:** NB03 1.1, 4 and 5.

**Concepts:** fair comparison · materiality vs statistical significance · pre-set decision rules · explainability cost · paired comparison · peeking at the test set · model risk

**Questions**

- ⭐ Q9.1 What was held the same between the two models, and why?
- ⭐ Q9.2 State the decision rule and the result. Why did the scorecard stay champion?
- Q9.3 The uplift is 0.0006 below the upper edge. How much confidence does that deserve?
- Q9.4 The test result was seen before the refit settings were chosen. Why did the author disclose it, and how serious is it?
- Q9.5 Why is a paired comparison of two models on the same applicants more precise than comparing two separate confidence intervals?
- Q9.6 When would a lender be right to choose the LightGBM model?

**Challenges**

- ⭐ C9.1 Give a two-minute verbal defence of keeping the scorecard. Then argue the other side.
- C9.2 Score the five personas with both models. Where do the PDs differ most, and do the grades?
- C9.3 **[raw data]** Run a paired bootstrap of the Gini difference. How often is the uplift above 0.03?

---

## Module 10: Risk grades and cut-offs

**Where to look:** `config/risk_grades.json`, `04_Final_Results_and_Reccomendations/deck/pd_recommendations.qmd`, `personas.json`.

**Concepts:** master scale · cut-off · approval rate vs bad rate · risk concentration · risk-based pricing · break-even PD · policy rules vs model scores · human override

**Questions**

- ⭐ Q10.1 What PD range does each grade cover? Which grade does a PD of exactly 3% get?
- Q10.2 Why use fixed PD bands instead of equal-sized groups?
- ⭐ Q10.3 What happens to approvals and defaults if Grade 5 is excluded?
- Q10.4 Why can't the deck name the best cut-off?
- Q10.5 Why are pensioners not scored, and what side effect does the app disclose?
- Q10.6 The base rate appears as 8.07%, 8.67% and 8.6%. Which population is each?

**Challenges**

- ⭐ C10.1 From `test_set_check` in `risk_grades.json`, rebuild the cut-off table: approval rate, approved default rate and defaults avoided.
- C10.2 Assume a good loan earns 8% of its value and a bad one loses 45%. What is the break-even PD, and which grades would you approve?
- C10.3 Change one thing at a time to move the Thin-Margin Earner to Grade 2, then to Grade 4. Which changes could a real applicant actually make?

---

## Module 11: App code path

**Where to look:** `pd_app/app.py`, `shared_stage.py`, `scorecard.py`, `theme.py`, `config/`.

**Concepts:** separation of concerns · configuration vs code · pure functions · dictionaries as records · one-row DataFrame · guard clauses · raising vs returning errors · Streamlit's rerun model · `st.form`, `st.cache_data`, `st.stop` · annuity formula

**Questions**

- ⭐ Q11.1 List the functions called, in order, between pressing "Score applicant" and seeing a PD.
- ⭐ Q11.2 What is the job of each file in `pd_app/`?
- Q11.3 Why does `validate` return lists while `engineer` raises an error?
- Q11.4 Out-of-policy applicants are blocked in two places. Where, and why both?
- Q11.5 Streamlit reruns the whole script on each interaction. What do `st.form` and `st.stop` do about that?
- ⭐ Q11.6 What does `metric_missing="empirical"` do in `to_woe`, and what happens without it?
- Q11.7 The form asks for one credit band but the model uses three scores. How is that handled, and what does it distort?
- Q11.8 The dataset has no interest rate or term. How does the app get `ANNUITY_CREDIT`?

**Challenges**

- ⭐ C11.1 Trace the Thin-Margin Earner on paper: form values, engineered row, WOE, PD, grade. Then print each stage and compare.
- ⭐ C11.2 For each task, name the file you would edit: change the assumed interest rate; add a loan term of 72 months; reword a grade label; change the page colours; block a new income type.
- C11.3 There is a spelling mistake in the browser tab title. Find it and fix it on a branch.
- C11.4 Score the same applicant with a purchase price of 450,000 and then 455,000. Explain the jump and why it matters for fairness.
- C11.5 `repayment` breaks when the assumed rate is 0. Work out why, then write a safe version with a test.
- C11.6 Models are reloaded from disk on every score. Find where, and sketch a fix with `st.cache_resource`.

---

## Module 12: Registry, saved models and deployment

**Where to look:** `pd_app/registry.py`, `registry/*/metadata.json`, `requirements.txt`.

**Concepts:** model registry · adapter pattern and shared contracts · dynamic import · serialisation with pickle and joblib · version pinning · model metadata and lineage · failing loudly vs gracefully · unsafe pickles

**Questions**

- ⭐ Q12.1 How does the app discover a model? What decides who is champion?
- ⭐ Q12.2 What contract must every adapter meet?
- Q12.3 What does `importlib.import_module(m["adapter"])` do that a normal import can't?
- Q12.4 `score_all` catches every exception. What is the benefit, and what is the cost when debugging?
- ⭐ Q12.5 Why are `optbinning` and `scikit-learn` pinned?
- Q12.6 Why should you never open a pickle from an untrusted source?
- Q12.7 In `score_all`, what does `base | adapter.score(...)` do when both have the same key?

**Challenges**

- ⭐ C12.1 Copy the registry folder to a temporary location, delete the challenger there, and call `registry.score_all(row, that_folder)`. Next, in the copy, replace `model.joblib` with a text file and score again. Finally delete the `version` line from its `metadata.json` and score once more. Why do the two failures behave differently?
- C12.2 Write a dummy adapter that always returns the base rate, give it a metadata file and get it into the results without touching `app.py`.
- C12.3 `lgbm_adapter.load_model` accepts a text path but `scorecard.load_model` does not. Find the one-line difference.

---

## Module 13: Testing

**Where to look:** `tests/test_parity.py`, `tests/test_lgbm_parity.py`.

**Concepts:** unit, parity and end-to-end tests · fixtures and scope · parametrised tests · floating-point tolerance · boundary testing · training-serving skew · what a test does not prove

**Questions**

- ⭐ Q13.1 What is training-serving skew, and which tests guard against it?
- Q13.2 Why compare with a tolerance of 1e-12 instead of exact equality?
- Q13.3 What does `@pytest.mark.parametrize` save in the risk grade test? Which values matter most?
- ⭐ Q13.4 The LightGBM parity test compares two results. Where does each come from, and what mistake could it miss?
- Q13.5 Why might a test suite pass while the model is still wrong for the business?

**Challenges**

- ⭐ C13.1 Run the tests on a fresh clone. How many pass, and why do the others stop?
- ⭐ C13.2 Break something on purpose: change a grade boundary in `risk_grades.json`, predict which tests fail, then run them. Undo it.
- C13.3 Add a test that every persona lands in its `target_grade`.
- C13.4 Send both models an occupation neither has seen, such as `Astronaut`. What does each do, and is silence the right behaviour?
- C13.5 Make tests that need missing data skip with a clear message instead of failing.

---

## Module 14: Shared library, notebooks and decks

**Where to look:** `lib/README.md`, `lib/credit_utils/__init__.py`, the first code cells of NB02, any `.qmd`.

**Concepts:** modules and packages · `sys.path` · re-exporting names · wrapper functions · type hints and docstrings · Quarto and reveal.js · embedding results in slides · hidden notebook state

**Questions**

- Q14.1 How does `find_repo_root` let a notebook import from `lib/`? What does it look for?
- Q14.2 What does `credit_utils/__init__.py` make importable directly?
- Q14.3 Two `credit_utils` modules contain only a description. Which?
- ⭐ Q14.4 Most of `lib/` is styling. Which files hold modelling logic worth reading closely?
- Q14.5 How do the decks keep their numbers matched to the model?

**Challenges**

- C14.1 Trace a chart colour from a deck back to where it is defined.
- C14.2 `find_repo_root` is copied into several notebooks and decks. List them, and explain why it can't simply be imported from `lib/`.
- C14.3 Fill the gap in `credit_utils/stats.py` with one function: a chi-square test for a categorical feature that also reports the base rate.

---

## Module 15: Limitations, fairness and monitoring

**Where to look:** main README section 11, `config/model_notes.json`, NB02 section 7, NB03 sections 7 and 8.

**Concepts:** proxy discrimination · population stability index (PSI) · data drift vs concept drift · calibration drift · recalibration (Platt and isotonic) · out-of-time validation · model governance · documentation as evidence

**Questions**

- ⭐ Q15.1 Name the five limitations you would raise first with a validator, in order of importance.
- Q15.2 What is a proxy variable? Which retained features would you test for gender?
- ⭐ Q15.3 What would you monitor monthly after launch, and which measures need outcomes that arrive later?
- Q15.4 The model is labelled "Not calibrated" yet its PDs track actual rates closely. How are both true?
- Q15.5 What evidence would make you rebuild the model rather than recalibrate it?

**Challenges**

- C15.1 Calculate the PSI between train and test PDs, using train deciles. Why is it nearly zero, and why is that not reassuring about the future?
- C15.2 Simulate drift: lower the `EXT_SOURCE_3` WOE for a random half of test applicants and recalculate PSI, Gini and average PD.
- C15.3 **[raw data]** Run the missing gender proxy check. See how well the 12 features predict gender, then compare average PDs and default rates by gender.
- C15.4 Draft a one-page monitoring plan with measures, frequency, thresholds and who acts.

---

## Capstones

Each one combines several modules and leaves something useful in the repo.

- ⭐ **1. Explain it end to end.** Without notes, take 10 minutes to go from raw data to a graded applicant, naming files as you go. Have a colleague or Copilot interrupt with questions.
- ⭐ **2. Close out notebook 02.** Correct the outdated numbers from C7.6, add the confidence intervals and write the blank findings summary.
- **3. Add reason codes.** Show the three features that raise an applicant's PD the most, using the contributions from C6.2. Decide what "raises" is measured against.
- **4. Fix the risk spikes. [raw data]** Rebin the two spiky features monotonically, refit, and report the Gini cost and the effect on the 24-month term. Save it as a new registry model rather than replacing the champion.
- **5. Validate it as an outsider.** Write a two-page review: what you tested, what you found, what must be fixed before use, and your overall view.
