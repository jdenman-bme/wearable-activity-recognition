# Machine learning

## Models

Every model is a scikit-learn `Pipeline`: median imputation, removal of constant columns, scaling
where needed, then the classifier.

| Model | Scaled | Settings searched |
|---|---|---|
| Dummy (most frequent class) | no | none |
| Logistic regression | yes | C = 0.01, 0.1, 1, 10 |
| K-nearest neighbors | yes | 5, 15 or 31 neighbors; uniform or distance weights |
| Random forest, 300 trees | no | features per split √p or 10%; leaf size 1 or 5 |
| Support vector machine | yes | linear or RBF kernel; C = 0.01, 0.1, 1, 10 |
| Gradient boosting, 150 rounds | no | learning rate 0.05 or 0.1; 7 or 31 leaves |

The grids are small on purpose. A larger search on 21 people would mostly fit noise in the folds.

## Preventing leakage

Neighboring windows share half their samples, and all of a person's windows share that person's gait
and phone position. A random split would put near-copies of training windows in the validation set.
The model would be rewarded for recognizing people, not activities.

| Risk | What the code does |
|---|---|
| Same person on both sides | Uses the official participant split; `check_participants_disjoint` verifies it |
| Same person in two folds | `StratifiedGroupKFold` with participant ID as the group |
| Scaling or imputation seeing validation data | Both are pipeline steps, refitted in each fold |
| Feature selection or PCA seeing validation data | Also pipeline steps |
| Test set influencing choices | `train_models.py` never loads the test partition; a test checks this |

`tests/test_data_leakage.py` also runs feature selection on pure noise and confirms that accuracy
stays near chance. Selecting features before splitting would fail that test.

**One leak cannot be fixed here.** The dataset authors scaled the 561 supplied features with limits
taken from all 30 participants. The 252 features computed in this project use one window at a time
and are not affected.

## Selection

1. Tune each model on each feature set with five participant-grouped folds, maximizing macro F1.
2. Pick the model and feature set with the highest mean macro F1.
3. Refit on all 21 training participants.
4. Evaluate on the nine test participants.

The best cross-validation score is slightly optimistic, because it is the best of several tried. The
held-out score does not have that problem. Test scores for the models that were not chosen are
reported for comparison only.

## Secondary studies

- **Sensors.** Logistic regression, random forest and SVM are tuned on accelerometer features,
  gyroscope features and both, with the same grids and folds. Two supplied features are angles
  between a gyroscope vector and gravity. They need both sensors, so they count only as combined.
- **Feature count.** Logistic regression on the top 10, 25, 50 and 100 features, ranked by an
  extra-trees forest or by ANOVA F, and on the same number of principal components. The chosen size
  is the smallest whose mean is within one standard error of the best.
- **Sedentary-posture proxy.** Sitting and lying against the rest, with the same folds.

## Uncertainty

The bootstrap resamples whole test participants 5,000 times and takes the 2.5th and 97.5th
percentiles. Sensor comparisons use the same resamples for both models, which gives an interval for
the *difference*. With nine participants these intervals are rough and probably somewhat too narrow.

## Metrics

For one activity, with true positives TP, false positives FP and false negatives FN:

$$\text{precision} = \frac{TP}{TP+FP}, \quad \text{recall} = \frac{TP}{TP+FN}, \quad
F_1 = \frac{2\,TP}{2\,TP + FP + FN}$$

Macro scores average the six activities equally. Weighted F1 weights them by window count. Balanced
accuracy is the mean recall, so for six classes it equals macro recall.
