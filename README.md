# Drug Discovery - Machine Learning team project

Seven notebooks: six model notebooks, one per classifier, plus one comparison notebook. Every notebook is
self-contained and runs on a clean Colab runtime (the first cell installs RDKit and gradio).

| file | what it is | owner |
|---|---|---|
| `01_DrugDiscovery_LogisticRegression.ipynb` | Logistic Regression, in depth | Member 1 |
| `02_DrugDiscovery_NaiveBayes.ipynb` | Gaussian Naive Bayes, in depth | Member 2 |
| `03_DrugDiscovery_DecisionTree.ipynb` | Decision Tree, in depth | Member 3 |
| `04_DrugDiscovery_RandomForest.ipynb` | Random Forest, in depth | Member 4 |
| `05_DrugDiscovery_KNN.ipynb` | K-Nearest Neighbours, in depth | Member 5 |
| `07_DrugDiscovery_XGBoost.ipynb` | XGBoost, in depth | Member 6 |
| `06_DrugDiscovery_Comparison.ipynb` | all six compared, winner, GUI, checklist | whole team |

Each of `01`-`05` and `07` trains and tunes **only its own model**: GridSearchCV, the five metrics, confusion matrix, ROC and
PR curves, a tuned threshold, the interpretation, and the newer-model bonus (B1). The comparison notebook runs the
same pipeline, trains all six on the same split, picks the winner, and puts the winner behind the Gradio screen.

## How to run

1. Upload `AChE_Bioactivity_data_1.csv` next to the notebook in Colab (the notebook opens the upload dialog by
   itself if the file is missing).
2. Runtime -> Run all.

The first code cell installs `rdkit`, `gradio` and, in `07`, `xgboost`, if the runtime does not have them. A CPU is enough; each notebook
takes one to three minutes.

## The dataset

A **ChEMBL bioactivity export for acetylcholinesterase (AChE)**: 15,542 measured activities in 45 columns, exactly as
ChEMBL exports it. AChE is the enzyme that breaks down acetylcholine, and inhibiting it is the mechanism behind a
class of Alzheimer's drugs, so "does this compound inhibit AChE, and how strongly" is a real drug-discovery question.

The target is built from the potency rather than given: a compound is **active** when its potency is **100 nM or
stronger**. Only IC50, Ki and Kd rows are potency, and the file mixes five units, so the potency has to be converted
to nM and reduced to one number per compound (the median over its measurements).

## The pipeline, in one page

1. **Audit.** Count what is actually wrong: missing SMILES, missing values, missing units, duplicate rows, duplicate
   compounds, and which measurement types and units the file really contains.
2. **Clean.** Keep potency rows only; drop rows with no SMILES, no unit or no value; convert pM/nM/uM/mM/M to nM and
   drop units that are not a concentration; standardise structures (largest fragment, canonical SMILES); collapse
   repeated measurements to the median potency per compound; label active at 100 nM.
3. **Featurize.** 17 RDKit descriptors + a 2,048-bit Morgan fingerprint + the Murcko scaffold of every compound.
4. **Split.** Scaffold split: whole scaffolds go to the test set, so the model is scored on chemical series it has
   never seen. The notebooks print the number of scaffolds shared between train and test, which is 0.
5. **Preprocess, fitted on the training set only.** Median imputation of non-finite descriptor values, clipping at
   the 1st/99th training percentile, standardisation, removal of constant fingerprint bits, one-hot encoding of the
   25 most frequent scaffolds.
6. **Balance.** 21% active, about 3.7 inactives per active. `class_weight='balanced'` where the model supports it,
   oversampling where it does not, and the notebooks measure what balancing changes.
7. **Tune and evaluate** each model: GridSearchCV on ROC-AUC, then accuracy, precision, recall, F1, ROC-AUC,
   confusion matrix, ROC and PR curves, and a decision threshold chosen on out-of-fold predictions.
8. **Compare, pick the winner, ship it.** The comparison notebook trains all five, ranks them on ROC-AUC, refits the
   winner, and exposes it in a Gradio screen that takes a SMILES string.

## Results on the scaffold split

Test set: 1,206 compounds, 203 of them active (16.8%). Sorted by ROC-AUC:

| model | accuracy | precision | recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Random Forest | 0.862 | 0.794 | 0.246 | 0.376 | **0.877** | 0.597 |
| XGBoost | 0.869 | 0.633 | 0.527 | 0.575 | 0.808 | 0.553 |
| Logistic Regression | 0.862 | 0.583 | 0.626 | 0.603 | 0.793 | 0.584 |
| K-Nearest Neighbours | 0.843 | 0.556 | 0.320 | 0.406 | 0.788 | 0.428 |
| Gaussian Naive Bayes | 0.631 | 0.262 | 0.655 | 0.374 | 0.641 | 0.230 |
| Decision Tree | 0.799 | 0.374 | 0.286 | 0.324 | 0.594 | 0.224 |

Random Forest wins on ROC-AUC and PR-AUC; the tuned XGBoost in `07` reaches ROC-AUC 0.838. Logistic Regression has the best F1, because at the 0.5 threshold it
actually predicts a reasonable number of actives while the forest stays conservative; that trade-off is exactly what
the threshold section of each notebook is about.

## Cover sheet, line by line

| # | requirement | points | where it is covered |
|---|---|---|---|
| 1 | GitHub teamwork, every member contributes | 3 | one model notebook per member; each member commits their own notebook on a branch and opens a pull request |
| 2 | Big, real, messy dataset | 3 | section 1 of every notebook: 15,542 raw ChEMBL measurements, 45 columns, 6,032 compounds after cleaning |
| 3 | Cleaning: missing values, duplicates, outliers, imbalance, encoding, scaling | 6 | sections 2, 3, 6, 7: the audit, the seven cleaning steps with row counts, the imputation table, outlier clipping, standardisation, one-hot encoding, class weighting |
| 4 | Train every model and justify the winner | 6 | `06_DrugDiscovery_Comparison.ipynb` section 8: all six models, metrics table, chart, stated winner |
| 5 | GridSearchCV tuning | 3 | section 8 of each model notebook (XGBoost in `07`): the grid, 3-fold CV on ROC-AUC, best parameters, refit |
| 6 | Accuracy, precision, recall, F1, ROC-AUC | 3 | section 9 of each model notebook plus the confusion matrix, ROC and PR curves in sections 10-11 |
| 7 | Individual discussion | 6 | each model notebook explains its own model in section 13 |
| B1 | Newer model version | +3 | section 14 of each model notebook: L1 + calibration (logistic), Bernoulli and Complement NB (Naive Bayes), Extra Trees (tree), HistGradientBoosting (forest), distance-weighted kNN, XGBoost's randomised variant |
| B2 | Simple app / GUI | +2 | section 10 of the comparison notebook: Gradio screen on the winning model |

The project idea in the brief is covered step by step: compounds with measured activity (section 1), featurization
into descriptors and fingerprints (section 4), prediction of active vs inactive (sections 8-12), and ranking plus
shortlisting of unseen compounds (section 11 of the comparison notebook).

## Honest notes for the discussion

* The missing values are real and they are in two places. In the file: 67 rows without a SMILES, 3,011 without a
  unit, 3,380 without a value. In the featurization: the charge-based descriptors (BCUT2D and the partial charges)
  return non-finite values for some compounds, and the notebook prints the count per descriptor before imputing.
* The duplicate removal is real too: 1,979 repeated measurements collapse into the median potency of their compound.
  The raw file has 6,954 duplicate SMILES in total, but most of those rows are not potency measurements and are
  already gone by the time the compounds are collapsed; the notebook prints the number it actually removes.
* Accuracy is never used to pick the winner: with 16.8% actives in the test set, a model that answers "inactive" for everything still
  scores 77.6%.
* Scores are lower than a random split would give, because the split is by scaffold. That is the realistic number
  for compounds the model has never seen.

## GitHub

Each member works on their own branch and opens a pull request for their own notebook:

```
git checkout -b member-1-logistic
git add 01_DrugDiscovery_LogisticRegression.ipynb
git commit -m "Member 1: logistic regression notebook"
git push origin member-1-logistic
```

Then open the pull request on GitHub and have another member review it. `README.md`, `06_DrugDiscovery_Comparison.ipynb`
and the CSV can be committed by whoever sets the repository up.
