# HD-Grade Plan — 36106 AT2: Vitamin Deficiency Multi-Class Classification

> **How to use this document**: this plan is the single source of truth for the assignment. It is referenced **before every code cell is written**. After plan approval, the first implementation action is to copy this file to `C:\Users\whyte\Documents\ML Assignment 2\PLAN.md` so it lives alongside the notebooks.

---

## Quick Reference Card (consult before every implementation step)

**Student info**
- `student_name = "Lakshya Punia"`, `student_id = "25382185"`
- File naming: `36106-26AU-AT2-25382185-{a|b|c|d|e|f|g}-{section}.ipynb`

**Fixed decisions — do not re-litigate during coding**
- Primary metric: **macro-F1**. Secondary: per-class recall for Scurvy and Night Blindness. Never rank models by accuracy.
- Splits: **GroupShuffleSplit keyed on `customer_id`**, 64% train / 16% val / 20% test, stratified within groups. `random_state=42` everywhere.
- CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` inside `GridSearchCV` / `RandomizedSearchCV`, `scoring='f1_macro'`.
- Every preprocessing step lives **inside a Pipeline / ColumnTransformer** so it re-fits per fold (leakage prevention).
- Test set is touched **exactly once**, in Experiment 4. Not during Exp 1–3 tuning.

**Drop list (PII — never goes into the model)**
`customer_id, patient_id, full_name, address, address_number, street_name, street_suffix, city, postcode, state, email, phone`

**Renames / fixes to apply in Preparation**
- `Peripheral neuropathy` → `has_peripheral_neuropathy`
- Replace negatives in 9 numeric columns with NaN (see table below)
- Replace literal `"Unknown"` strings with NaN in 7 categorical columns
- Recompute `symptoms_count` as sum of the 8 binary `has_*` columns

**Negative-value columns to NaN-ify** (physiologically impossible)
`vitamin_a_intake, vitamin_c_intake, vitamin_d_intake, vitamin_e_intake, vitamin_b12_intake, folate_intake, calcium_intake, iron_intake, serum_vitamin_d, serum_vitamin_b12, serum_folate`

**"Unknown" string columns to NaN-ify**
`smoking_status, alcohol_consumption, exercise_level, diet_type, sun_exposure_type, income_band, latitude_band`

**Engineered features to create**
1. `deficiency_count` — # of the 8 vitamin intakes below 67% RDA
2. `intake_serum_ratio_d`, `intake_serum_ratio_b12`, `intake_serum_ratio_folate`
3. `hemoglobin_zscore_by_gender`
4. `age_group` (child / adult / elderly, ordinal)
5. `alcohol_missing` indicator (preserves signal from 33.7% missingness)

**Experiment map**
| # | Notebook | Title | Champion decision point |
|---|---|---|---|
| 1 | `d-experiment-1` | Algorithm screening (6 sklearn candidates) | **Pick champion here** — used by Exp 2–4 |
| 2 | `e-experiment-2` | Deep hyperparameter tuning + refined feature set | Produces tuned champion |
| 3 | `f-experiment-3` | Class-imbalance handling (class_weight / SMOTE / SMOTE-Tomek) | Produces imbalance-aware champion |
| 4 | `g-experiment-4` | Calibration + soft-voting ensemble + per-class threshold tuning + **final test-set eval** | Production-candidate model |

**Hard rules**
- sklearn only for algorithms (brief constraint). `imblearn` allowed for SMOTE (preprocessing, not an algorithm).
- Every experiment cell where hyperparameters are tuned must use `RandomizedSearchCV` or `GridSearchCV` — never manual single-fit.
- Every experiment ends with: (a) validation macro-F1 + per-class report + confusion matrix, (b) explicit `experiment_outcome` label (Confirmed / Partial / Rejected), (c) written recommendation for next experiment.
- Random seed `42` for every splitter, resampler, and estimator that supports it.
- Altair for viz (matches existing EDA notebook).
- Never import XGBoost / LightGBM / CatBoost (violates sklearn-only rule).

---

## Context

This is the plan for UTS 36106 Assignment 2 (due Thursday, worth 100 pts). The task is a 5-class classification problem (Healthy / Anemia / Rickets_Osteomalacia / Night_Blindness / Scurvy) predicting vitamin-deficiency disease from patient demographics, lifestyle, vitamin intake, serum biomarkers, and clinical symptoms.

Target grade: **High Distinction (≥85%)**. The rubric rewards (1) clean code + viz, (2) pertinent scientific experimentation, (3) depth of ethics/privacy analysis, (4) strong justification of models/transformations/hyperparameters, (5) quality of written report. A standard "try 4 algorithms and pick the best" run will not clear HD — the work must look like a real data scientist's investigation, with hypotheses, fair comparisons, per-class evaluation, leakage controls, and business framing.

This plan was built on a hands-on dataset audit that uncovered **nine concrete discrepancies** the templates do not flag for you; addressing them properly is the single largest differentiator vs. a D-grade submission.

---

## Part 1 — Dataset Audit (findings from `disease.csv`, n=5,800, 45 cols)

| # | Issue | Evidence | Why it matters for HD |
|---|---|---|---|
| **1** | **Duplicate customer_id → leakage risk** | 800 `customer_id`s appear twice (5,000 unique customers, 5,800 rows). **Every repeat customer has the same diagnosis.** | A random `train_test_split` will put both visits of the same person in different folds → model memorises customers, not diseases. **Must split by `customer_id` (GroupShuffleSplit / GroupKFold).** Most students will miss this — flagging it is HD-level insight. |
| **2** | **Physiologically impossible negatives** | 9 columns contain negatives: `vitamin_d_intake` 72 rows (min −24.2), `serum_vitamin_d` 85 rows (min −20.4), `serum_vitamin_b12` 35 rows (min −201.3), `calcium_intake` 49, `vitamin_a_intake` 38, `serum_folate` 2, etc. | Intake as % of RDA and serum concentrations cannot be negative. Treat as missing (NaN) then impute. |
| **3** | **33.7% missingness in `alcohol_consumption`** | 1,952 NaN + 51 "Unknown" → ~34.5% unusable | Options: drop column, or create `alcohol_missing` indicator + impute mode. Recommend **indicator + impute** to preserve potential signal from missingness itself. |
| **4** | **"Unknown" strings as categorical values** | 7 categorical columns contain literal `"Unknown"`: `sun_exposure_type` 179, `income_band` 191, `exercise_level` 118, `latitude_band` 62, `alcohol_consumption` 51, `diet_type` 44, `smoking_status` 36 | Convert "Unknown" → NaN so they're treated consistently with real missing, then apply the same imputation strategy. |
| **5** | **Naming inconsistency** | `Peripheral neuropathy` uses a space and lacks the `has_` prefix; all other symptoms are `has_*` snake_case | Rename to `has_peripheral_neuropathy` for consistency, downstream code, and readability. |
| **6** | **`symptoms_count` integrity failure** | `symptoms_count` matches the sum of the 8 binary symptom columns in only 5,384/5,800 rows (92.8%). 416 rows disagree. | Either recompute `symptoms_count` from binary columns, or drop it. Recommend **recompute** — cleaner, removes redundancy as a point of failure. |
| **7** | **Extreme serum outliers below clinical floors** | `serum_vitamin_b12` 207 rows <100 pg/mL (deficiency cutoff), `serum_vitamin_d` 169 <5 ng/mL, `serum_folate` 32 <2 ng/mL | Some are legitimate (deficient patients); some are impossible (negatives). Winsorise only physiologically-impossible values; keep clinically-low-but-valid values as signal. |
| **8** | **Heavy class imbalance, 12.1:1** | Healthy 2,121 (36.6%) / Anemia 1,805 (31.1%) / Rickets 1,429 (24.6%) / Night Blindness 269 (4.6%) / Scurvy 176 (3.0%) | Accuracy is meaningless. Primary metric = **macro-F1**. Secondary = per-class recall for Scurvy and Night Blindness. Use stratified splits. |
| **9** | **Strong collinearity among intake↔serum pairs** | `vitamin_d_intake ↔ serum_vitamin_d` r=0.83; `vitamin_b12_intake ↔ serum_vitamin_b12` r=0.78; `folate_intake ↔ serum_folate` r=0.75 | For linear models (Logistic Regression), this destabilises coefficients. For tree models it's fine. Discuss in feature-selection approach; consider regularised linear or tree-based champion. |

**Feature signal ranking (mutual information with target)** — informs which features to keep / engineer:
```
vitamin_d_intake        0.443   symptoms_count           0.353
serum_vitamin_d         0.349   vitamin_b12_intake       0.345
serum_vitamin_b12       0.244   iron_intake              0.224
vitamin_c_intake        0.210   vitamin_a_intake         0.208
Peripheral neuropathy   0.174   folate_intake            0.166
calcium_intake          0.163   has_memory_problems      0.131
has_fatigue             0.118   vitamin_e_intake         0.117
has_muscle_weakness     0.106   serum_folate             0.105
has_bone_pain           0.100   ...
hemoglobin_levels       0.038   bmi                      0.040
age                     0.020
```
→ Low-signal features (bmi, age, hemoglobin) can be dropped in one feature-selection approach and kept in another for comparison.

**Deployment leakage caveat**: all 8 symptom columns are typically recorded **at or after** diagnosis. A model that uses them assumes symptoms are already captured — fine for a clinical triage system, but not for pre-screening. This must be discussed in the ethics / report sections.

**PII columns to drop** (12): `customer_id, patient_id, full_name, address, address_number, street_name, street_suffix, city, postcode, state, email, phone`. Keep only `gender, age, birth_country` as demographics and `latitude_band` as geographic proxy.

---

## Part 2 — Strategic Decisions

### Metric stack
- **Primary**: macro-F1 (equal weight to all 5 classes, insensitive to imbalance)
- **Secondary**: per-class recall for Scurvy + Night Blindness (business cost of missed rare diagnoses)
- **Tertiary**: weighted-F1 + balanced accuracy + full classification_report + confusion matrix per model

### Splitting strategy (the leakage control)
Because 800 customers have 2 visits, use `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` keyed on `customer_id`, then a second `GroupShuffleSplit(test_size=0.20)` on the remainder for val. Final: 64% train / 16% val / 20% test, stratified by disease class within each group-aware split via a custom wrapper. Save the splits in Preparation so every experiment uses the same cut.

### Pipeline discipline (leakage prevention)
Every fit — imputation, scaling, SMOTE — goes **inside** a `sklearn.pipeline.Pipeline` (or `imblearn.pipeline.Pipeline` when SMOTE is involved) so it is re-fit per CV fold. No data-peeking. This is a direct reference in `scikit-learn.org/stable/common_pitfalls.html`.

### CV protocol
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` inside `GridSearchCV` / `RandomizedSearchCV`, scoring on `f1_macro`. Use **GroupKFold** inside Preparation just to confirm no customer-leakage.

### Libraries
- **sklearn only** for algorithms (per brief)
- `imblearn` permitted for SMOTE (not an algorithm — a preprocessing util)
- `altair` for viz (consistent with template)

---

## Part 3 — Notebook-by-Notebook Plan

### A. `a-EDA.ipynb` (polish — already ~85% done)

Already strong: business objective, target distribution, vitamin/serum/symptom/lifestyle sections, feature insights.

**Fixes needed**:
1. Clean up the `feature_n_insights` workaround (cell-ordering hack currently exists — remove and define variable in the correct cell).
2. Add the **customer_id duplication finding** — this is the single most important EDA insight. Show the `groupby(customer_id).size()` distribution and the fact that repeat-visit customers always share the same diagnosis.
3. Add a **clinical-range violation table** (count of below-floor and negative values per biomarker) — currently only mentioned in passing.
4. Add a **data-integrity** note on the `symptoms_count` vs binary-sum mismatch.

### B. `b-Preparation.ipynb` (heavy lift)

**A. Feature Selection** (two+ approaches as required by template):
- **Approach 1 — Domain + PII**: drop PII (12 cols), keep clinically-relevant domains. Justify per column.
- **Approach 2 — Statistical**: mutual-information ranking → keep top-k (e.g. top 20) and show MI-vs-rank plot.
- **Approach z (final)**: intersection/union decision. Final `features_list` = demographics + lifestyle + intake + serum + symptoms (renamed) ≈ 28 columns.

**B. Data Cleaning** (addresses audit items 2, 4, 5, 6, 7):
- B.1 Rename `Peripheral neuropathy` → `has_peripheral_neuropathy`
- B.2 Replace negative values in 9 numeric cols with NaN
- B.3 Replace "Unknown" strings with NaN
- B.4 Recompute `symptoms_count` from the 8 binary symptoms
- B.5 (optional) clip extreme-low serum values below impossible thresholds

**C. Feature Engineering**:
- C.1 `deficiency_count` — # of vitamin intakes below 67% RDA (domain threshold). Strong feature for multi-deficiency patients.
- C.2 Intake-to-serum ratios for D, B12, folate (captures absorption efficiency — 3 new features).
- C.3 `hemoglobin_zscore_by_gender` — hemoglobin's clinical reference band is gender-specific.
- C.4 `age_group` ordinal (child / adult / elderly) — Rickets / Osteomalacia incidence splits on this.
- C.5 `alcohol_missing` indicator (preserves information in 33.7% missingness).

**D. Data Preparation for Modeling**:
- D.1 **Group-aware stratified split by `customer_id`** (64/16/20). Save split indices.
- D.2 Imputation: numeric → median, categorical → most_frequent (inside `ColumnTransformer`, fit only on train).
- D.3 Scaling: `StandardScaler` on numeric (required for linear/SVM, harmless for trees).
- D.4 Encoding: `OneHotEncoder(handle_unknown='ignore')` on categoricals.
- D.5 Save the fitted preprocessor as a pickle **and** save `X_train/val/test` + `y_train/val/test` CSVs as the template expects.

### C. `c-Baseline.ipynb`

- Baseline 1: `DummyClassifier(strategy='stratified')` — true null baseline.
- Baseline 2: `LogisticRegression(max_iter=2000, class_weight='balanced', multi_class='multinomial')` with defaults — interpretable floor.
- Report both on val + test, with full classification_report + confusion matrix.
- Metric justification cell: macro-F1 (primary), per-class recall for rare classes, weighted-F1 for overall, accuracy as reference only. Tie to business cost asymmetry.

### D. `d-experiment-1.ipynb` — Algorithm Screening

- **Hypothesis**: "Ensemble tree methods (Random Forest, Gradient Boosting, HistGradientBoosting, ExtraTrees) will outperform linear (Logistic Regression) and distance-based (KNN) models on macro-F1, due to non-linear feature interactions and robustness to heterogeneous feature types."
- **Approach**: six sklearn candidates, light `RandomizedSearchCV` (n_iter=20, 5-fold stratified CV, scoring=`f1_macro`). Fair comparison: same pipeline, same CV splits.
- Candidates: `LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier`, `ExtraTreesClassifier`, `SVC` (`probability=True`), optionally `KNeighborsClassifier`.
- **Output**: ranked leaderboard (mean CV macro-F1 ± std, training time, per-class recall), champion selection with justification.
- **Conclusion**: select champion for Exp 2–4.

### E. `e-experiment-2.ipynb` — Deep Hyperparameter Tuning + Refined Features

- **Hypothesis**: "Focused hyperparameter tuning of the Exp-1 champion over a wider grid, combined with feature-engineering refinement (dropping low-MI features and adding interaction terms), will improve validation macro-F1 by ≥3 percentage points over Exp 1."
- **Approach**:
  - Expanded `GridSearchCV` or `RandomizedSearchCV` (n_iter=100+) on champion.
  - Validation curves for the 2–3 most important hyperparameters.
  - Feature subset comparison: full vs top-15-by-MI vs top-15-by-RF-importance.
- **Output**: tuned model, learning curves (to diagnose over/under-fitting), final feature set.

### F. `f-experiment-3.ipynb` — Class Imbalance Handling

- **Hypothesis**: "Explicit imbalance-handling will improve Scurvy and Night Blindness recall by ≥10 percentage points vs Exp 2 without degrading macro-F1 on majority classes by more than 2 points."
- **Approach — compare 4 techniques on the tuned champion**:
  1. `class_weight='balanced'` (baseline from Exp 2).
  2. Custom class weights skewed harder toward minorities.
  3. SMOTE (`imblearn.over_sampling.SMOTE`) inside `imblearn.pipeline.Pipeline` — fit only on training folds.
  4. SMOTE-Tomek hybrid.
- **Output**: 4-way comparison table, confusion matrices, per-class precision/recall/F1 deltas.

### G. `g-experiment-4.ipynb` — Calibration, Ensembling & Final Test Evaluation

- **Hypothesis**: "A calibrated soft-voting ensemble of the Exp-3 winner plus two diverse models, combined with threshold tuning on minority-class probabilities, will deliver the best per-class recall on Scurvy / Night Blindness while matching or beating macro-F1 of Exp 3."
- **Approach**:
  - `CalibratedClassifierCV` (isotonic) on the Exp-3 winner.
  - `VotingClassifier(voting='soft')` combining calibrated champion + 1 diverse tree ensemble + Logistic Regression.
  - Decision-threshold tuning per class (one-vs-rest probability thresholds) to maximise minority recall.
  - **Commit the final model and evaluate once on the held-out test set.**
- **Output**: single production-candidate model, final test-set metrics, global + local interpretability (permutation importance + 2–3 per-class example predictions with explanations).

### H. `z-report.docx` (≤3,500 words)

Structure (map to rubric criteria):
1. **Business context & use case** (criterion 4) — preventive healthcare, personalised vitamin plans, cost of FN vs FP per class.
2. **Dataset summary** (criterion 2) — the 9 discrepancies table, mitigations taken.
3. **Methodology** (criterion 4) — pipeline, group-aware split, CV, metrics.
4. **Experiments** (criterion 2+4) — hypothesis → method → result → conclusion for each.
5. **Results** (criterion 4) — final confusion matrix on test, per-class metrics, 3 correct and 3 incorrect examples with error analysis.
6. **Business impact** (criterion 3+4) — expected ROI of correct Scurvy/Night Blindness recall, cost of misclassification.
7. **Ethics & privacy** (criterion 3) — see Part 4.
8. **Recommendations & deployment** (criterion 3+4) — what to do before production, monitoring plan, retraining cadence.

---

## Part 4 — Ethics & Privacy (15 pts — commonly under-delivered)

Must cover:
1. **PII handling**: 12 PII fields dropped pre-modelling; data stewardship note on retention.
2. **Demographic bias**: age, gender, income_band, latitude_band — check model performance parity across groups (per-group macro-F1 on test set). Flag any disparity >5%.
3. **Indirect harms**: false negative on Scurvy in an elderly patient can delay treatment; false positive on Healthy may cause unnecessary anxiety / over-supplementation. Quantify asymmetry.
4. **Deployment caveat**: symptom columns are recorded at/after diagnosis — the model is a triage assistant, not a screening tool for undiagnosed patients. State this explicitly.
5. **Indigenous-peoples consideration** (rubric calls this out): dataset has no ethnicity column; model must not be assumed valid for sub-populations not represented; recommend stratified evaluation if ethnicity joins the pipeline.
6. **Consent & purpose limitation**: model designed for personalised supplementation guidance, not insurance underwriting — document purpose limitation.

---

## Part 5 — HD Rubric Alignment Checklist

| Criterion | Pts | HD requires | Our plan delivers |
|---|---|---|---|
| Code & viz quality | 20 | 90–100% complete, efficient, documented, no errors | Pipelines everywhere, 5–7 Altair charts per experiment, clear comments explaining *why* |
| Scientific experimentation | 20 | Narrowly focused hypotheses, excellent anomaly identification, correct quantitative analysis, clear conclusions | Every experiment has pre-stated testable hypothesis + outcome label (Confirmed / Partial / Rejected) |
| Ethics depth | 15 | Critical affected parties (direct + indirect, including Indigenous considerations), extensive reflection, clear business-objective links | Full Part 4 above, quantified per-group parity |
| Justification strength | 25 | Realistic goals, thorough data analysis, ML theory grounding, external-literature references, reproducible methods | Citations to sklearn docs, domain references for clinical thresholds, all seeds fixed |
| Report clarity | 20 | Concise, professional, appropriate viz, accurate displays, no irrelevant data | Word-budgeted to 3,500 with visual-first structure |

---

## Part 6 — Verification / How to Test End-to-End

1. **Run all 7 notebooks top-to-bottom in order** (a → b → c → d → e → f → g). Each must execute without error.
2. **Confirm group-aware split**: no `customer_id` present in both train and test. Assert in Preparation.
3. **Confirm no preprocessing leakage**: each CV fold re-fits imputers/scalers/SMOTE (inside Pipeline).
4. **Confirm metric reporting**: every experiment prints macro-F1, weighted-F1, per-class report, confusion matrix on both val and test.
5. **Confirm reproducibility**: fixed `random_state=42` everywhere; re-running yields identical numbers.
6. **Confirm output artefacts**: 7 `.ipynb`, 7 `.pdf`, 1 `.docx`, 1 `.zip` (16 files total, matching brief).
7. **Sanity check on test set**: only touched once, in Experiment 4 — never peeked at during Exp 1–3 tuning.
8. **Report word-count check**: ≤3,500.

---

## Critical files to create / modify

- `36106-26AU-AT2-25382185-a-EDA.ipynb` (polish — clean up cell-ordering bug, add 3 new insights)
- `36106-26AU-AT2-25382185-b-Preparation.ipynb` (heavy lift — implement all cleaning, engineering, group-aware split)
- `36106-26AU-AT2-25382185-c-Baseline.ipynb` (2 baselines, metric justification)
- `36106-26AU-AT2-25382185-d-experiment-1.ipynb` (screen 6 algorithms)
- `36106-26AU-AT2-25382185-e-experiment-2.ipynb` (deep HP tuning)
- `36106-26AU-AT2-25382185-f-experiment-3.ipynb` (imbalance handling)
- `36106-26AU-AT2-25382185-g-experiment-4.ipynb` (calibration + ensemble + test)
- `36106-26AU-AT2-25382185-z-report.docx` (3,500-word report)

Existing utilities being reused:
- `utstd` framework (`AtFolder`, `print_tile`) — already in every template, no changes.
- `pandas`, `altair`, `sklearn.pipeline.Pipeline`, `sklearn.compose.ColumnTransformer`, `sklearn.model_selection.{GroupShuffleSplit, StratifiedKFold, GridSearchCV, RandomizedSearchCV}`, `sklearn.metrics.{classification_report, confusion_matrix, f1_score}`.
- `imblearn.over_sampling.SMOTE` + `imblearn.pipeline.Pipeline` (Exp 3 only).

---

## First implementation action (post-approval)

Before writing any notebook code, copy this plan to the project directory so it is co-located with the notebooks for day-to-day reference:

```
copy "C:\Users\whyte\.claude\plans\i-want-to-tackle-jazzy-diffie.md"  "C:\Users\whyte\Documents\ML Assignment 2\PLAN.md"
```

The project-level `PLAN.md` becomes the canonical reference during implementation. Any decision changes during coding get written back to this file so the two stay in sync.

---

## Open design choices (defaults chosen, flag if you disagree)

1. **Symptoms as features**: included, with a deployment-caveat note in ethics section. Alternative: run a parallel "pre-diagnosis" variant excluding symptoms. *Default: include, document caveat.*
2. **imblearn**: used for SMOTE. Brief restricts *algorithms* to sklearn; SMOTE is preprocessing. *Default: use imblearn.*
3. **Repeat-visit customers**: kept in dataset, split by customer_id. Alternative: drop second visits. *Default: keep, group-split.*
4. **Alcohol column**: kept with missingness indicator. Alternative: drop. *Default: keep + indicator.*

---

## Sources

- [scikit-learn Cross-validation docs](https://scikit-learn.org/stable/modules/cross_validation.html)
- [scikit-learn Common pitfalls & recommended practices](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn Nested cross-validation example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
- [Machine Learning Mastery — Multi-Class Imbalanced Classification](https://machinelearningmastery.com/multi-class-imbalanced-classification/)
- [Handling Imbalanced Datasets in scikit-learn — Data Science Horizons](https://datasciencehorizons.com/handling-imbalanced-datasets-in-scikit-learn-techniques-and-best-practices/)
- [Balancing the Scales — arXiv 2409.19751](https://arxiv.org/html/2409.19751v1)
- [Prevent Data Leakage in Cross-Validation — Medium](https://medium.com/@pacosun/split-smart-avoiding-data-leakage-in-cross-validation-894863a93553)
