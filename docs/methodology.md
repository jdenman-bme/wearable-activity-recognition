# Methodology

How the study was done, in order. Details are in [signal processing](signal_processing.md) and
[machine learning](machine_learning.md), and caveats in [limitations](limitations.md).

## 1. Data

The UCI HAR dataset holds 10,299 windows from 30 people and six activities. Before any modeling, the code
confirmed that there are no missing values or duplicate rows, that labels and participant IDs match the
documentation, and that no participant is in both partitions.

![Windows per participant](../figures/02_participants.png)

Two findings shaped the design:

- 95% of consecutive windows from the same person and activity share exactly half their samples, so
  windows are not independent.
- 171 scaling limits of the supplied features are reached only by test participants. The authors must
  have scaled all 30 people together.

Classes are nearly balanced, with 14% to 19% of windows each.

## 2. What the signals show

![Acceleration for each activity](../figures/03_acceleration_signals.png)

- **Walking** produces a burst of acceleration at each foot strike. The median dominant frequency of
  total acceleration was 1.6 Hz for level walking and going upstairs, and 2.0 Hz going downstairs. These
  are single frequency bins, 0.39 Hz apart, so they are approximate.
- **Going downstairs** has the largest impacts, because the body lands from a height at each step. Median
  body acceleration was 0.45 g RMS, against 0.31 g for level walking.
- **Lying down** moves gravity off the phone's x axis, from about 1.0 g to 0.1 g.
- **Sitting and standing** both keep gravity near the x axis with almost no movement. The clearest
  difference is small rotations: they varied more in standing for all 21 training participants, which is
  consistent with postural sway.

![Time and frequency](../figures/05_time_and_frequency.png)

PCA separates moving from still activities along the first component, and sitting and standing overlap.
This is a picture of the data, not evidence about how a classifier will perform.

![PCA](../figures/06_pca.png)

## 3. Features

- **A, supplied:** the authors' 561 features.
- **B, extracted:** 252 time- and frequency-domain features computed here.

## 4. Models and validation

Six classifiers were tuned on each feature set with five participant-grouped folds of the 21 training
participants. The highest mean macro F1 decided the final model. All test scores were computed after that.

## 5. Further analyses

Sensor comparison, feature count, permutation importance, SHAP and the sedentary-posture proxy. SHAP uses
the best tree model on feature set B, because those features have physical units. It is therefore *not* an
explanation of the final model. Permutation importance covers the final model.

## 6. Reproducing the results

```
python scripts/download_data.py
python scripts/train_models.py
python scripts/run_evaluation.py
python scripts/generate_figures.py
```

Training took about half an hour on a 14-thread laptop and evaluation about five minutes. Seeds are fixed.
Small differences are possible with other library versions; the committed results used Python 3.15,
scikit-learn 1.10, SciPy 1.18, NumPy 2.5 and SHAP 0.54.
