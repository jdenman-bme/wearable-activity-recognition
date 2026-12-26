# Human Activity Recognition Using Wearable Sensor Data

[![Tests](https://github.com/jdenman-bme/wearable-activity-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/jdenman-bme/wearable-activity-recognition/actions/workflows/tests.yml)

A machine learning and signal processing pipeline that recognizes six physical activities from a
waist-worn accelerometer and gyroscope. It measures how well that works **for people the model has never
seen**, and which measurements make it possible.

![Acceleration signals for six activities](figures/03_acceleration_signals.png)

## Main results

**96.2% accuracy on nine unseen participants** (95% interval 93.9% to 98.0%; macro F1 0.962), using a
linear support vector machine chosen by cross-validation on 21 other people.

| Question | Answer |
|---|---|
| Hardest activities to separate? | Sitting and standing: 71 of 113 test errors |
| Accelerometer or gyroscope? | Accelerometer 90.6%, gyroscope 81.2%, **both 96.2%** |
| Most important signal? | Gravity direction, which shows posture; then gyroscope features |
| Are fewer features enough? | 100 of 561 features cost about 0.01 in cross-validated macro F1 |
| Does it work equally well for everyone? | No. Test participants ranged from 89.5% to 99.2% |
| Sedentary postures against the rest? | 96.7% accuracy, 92.8% sensitivity, 98.9% specificity |

## Why it matters

Activity monitors support research on sedentary behavior, rehabilitation, gait and falls. They are only
useful if they work for a new person without retraining. Many reported accuracies are inflated because
windows from the same person appear in both training and test data [8]. This project keeps people separate
throughout.

## Data and sensors

The [UCI Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K) dataset has 30
adults aged 19 to 48 who performed six activities with a phone on the waist: 10,299 windows of 2.56 s at
50 Hz. The training set has 21 people and the test set 9, with none in both.

- The **accelerometer** measures movement plus gravity, in g. At rest, the direction of gravity shows
  posture.
- The **gyroscope** measures rotation, in rad/s. It captures trunk and pelvic motion.

The signals arrive already filtered, separated from gravity and windowed, and this project does not repeat
those steps. See [data/README.md](data/README.md) for file details and licensing.

## Method

1. **Features.** Two sets are compared: **A**, the 561 supplied with the dataset, and **B**, 252 computed
   here from the signals (statistics, spectral features and axis correlations).
   [Definitions](docs/signal_processing.md)
2. **Models.** Dummy baseline, logistic regression, k-nearest neighbors, random forest, support vector
   machine and gradient boosting. [Details](docs/machine_learning.md)
3. **Validation.** Five folds that keep each person whole. Scaling and feature selection are refitted in
   every fold. The training script never loads the test set, and an automated test enforces that.
4. **Uncertainty.** Intervals come from resampling people, because overlapping windows are not
   independent.

## Results

| Features | Model | Cross-validation macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| A | **Support vector machine (selected)** | **0.937 ± 0.039** | **0.962** | **0.962** |
| A | Logistic regression | 0.935 ± 0.038 | 0.955 | 0.954 |
| A | Gradient boosting | 0.933 ± 0.044 | 0.949 | 0.949 |
| B | Gradient boosting | 0.925 ± 0.048 | 0.938 | 0.938 |
| B | Support vector machine | 0.924 ± 0.035 | 0.929 | 0.929 |
| B | Logistic regression | 0.920 ± 0.037 | 0.922 | 0.923 |
| B | Random forest | 0.916 ± 0.042 | 0.927 | 0.926 |
| A | Random forest | 0.903 ± 0.060 | 0.929 | 0.927 |
| A | K-nearest neighbors | 0.880 ± 0.034 | 0.890 | 0.887 |
| B | K-nearest neighbors | 0.872 ± 0.039 | 0.875 | 0.873 |
| both | Dummy | 0.053 ± 0.002 | 0.182 | 0.051 |

Cross-validation shows mean ± standard deviation over folds. The leading models differ by less than the
spread between folds, so their order is uncertain. Set A may be slightly favored, because its authors
scaled it using all 30 participants.

![Confusion matrix](figures/08_test_confusion_matrix.png)

**People differ more than models do.** Leaving out each training participant in turn gave 94.0% on average
but only 71.5% for participant 14, whose phone had the largest tilt from the
typical position (about 20° when standing).

![Accuracy for each participant](figures/10_participant_performance.png)

### Sensor comparison

Adding the gyroscope to the accelerometer raised test accuracy by 5.6 points (95% interval 2.8 to 8.8).
It reduced confusion between types of walking, as expected. It also cut sitting/standing mix-ups from 164
to 71. Rotation varied more in standing than in sitting for all 21 training participants, which is
consistent with postural sway.

For a device designer, an accelerometer alone keeps most of the performance with one sensor and fewer
features. The gyroscope earns its place when sitting, standing or stairs matter. Power use was not
measured here.

![Sensor comparison](figures/11_sensor_comparison.png)

### Explainable AI

Shuffling all gravity features together cost the final model 0.27 in macro F1, far more than any other
signal. No single gravity feature cost more than 0.01, because the others stand in for it. SHAP values for
a gradient boosting model on set B agree that posture-related acceleration comes first.

These methods show what a model uses, not what causes an activity.

![Importance of each signal](figures/19_family_importance_a.png)

![SHAP summary for standing](figures/13_shap_summary_standing.png)

### Number of features

![Performance against feature count](figures/14_feature_count.png)

### Sedentary-posture proxy

Sitting and lying against standing and walking gave a ROC AUC of 0.995. Sedentary behavior is formally
*waking* behavior with low energy expenditure in a sitting, reclining or lying posture [11]. This dataset
records only posture, so the result is a **proxy**, not a validated measure of sedentary behavior.

![ROC curve](figures/15_sedentary_roc.png)

## Dashboard

![Dashboard overview](docs/images/app_overview.jpg)

Eight tabs cover the signals, single predictions, model comparison, explanations, sensors and methods. The
results tabs work straight after installation. The sensor explorer needs the dataset, and single
predictions also need the trained model.

![Model comparison tab](docs/images/app_models.jpg)

## Run it

Needs Python 3.11 or later.

```
git clone https://github.com/jdenman-bme/wearable-activity-recognition.git
cd wearable-activity-recognition
python -m venv .venv
.venv\Scripts\activate          # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

To reproduce everything:

```
python scripts/download_data.py      # 58 MB from UCI, checked against a hash
python scripts/train_models.py       # about half an hour on a laptop
python scripts/run_evaluation.py     # held-out results
python scripts/generate_figures.py   # every figure above
```

To run the tests, which use synthetic data and do not need the dataset:

```
pytest
```

## Repository layout

| Path | Contents |
|---|---|
| `src/wearable_har/` | The package: loading, features, models, evaluation, explanations, figures |
| `scripts/` | Download, train, evaluate and draw figures |
| `app.py` | Streamlit dashboard |
| `notebooks/` | Seven executed notebooks, from exploration to sedentary analysis |
| `results/` | Tables behind every number above |
| `figures/` | Figures at 300 DPI |
| `docs/` | [Methodology](docs/methodology.md), [walkthrough](docs/project_walkthrough.md), [limitations](docs/limitations.md) |
| `tests/` | Unit, leakage and dashboard tests, run by GitHub Actions on Python 3.11 and 3.14 |

## Limitations

- Thirty adults and six scripted activities, with nine people in the test set.
- One phone at the waist. Results may not carry over to a wrist device or to free-living behavior.
- Everyone shared the same device and protocol, so this is not external validation.
- High accuracy does not show clinical usefulness, and nothing was run on wearable hardware.

The [full list](docs/limitations.md) covers data, evaluation and interpretation. This is an educational
project and is not for clinical use.

## Next steps

External validation on other datasets, wrist and free-living data, activity transitions, adapting to one
person, deep learning on raw signals, real-time use, and combining motion with EEG or other signals.

## References

1. Anguita D, Ghio A, Oneto L, Parra X, Reyes-Ortiz JL. A public domain dataset for human activity
   recognition using smartphones. *ESANN* 2013.
2. Reyes-Ortiz J, Anguita D, Ghio A, Oneto L, Parra X. Human Activity Recognition Using Smartphones
   [dataset]. UCI Machine Learning Repository, 2013. [doi:10.24432/C54S4K](https://doi.org/10.24432/C54S4K)
3. Bulling A, Blanke U, Schiele B. A tutorial on human activity recognition using body-worn inertial
   sensors. *ACM Comput Surv* 2014;46(3):1–33. [doi:10.1145/2499621](https://doi.org/10.1145/2499621)
4. Lara OD, Labrador MA. A survey on human activity recognition using wearable sensors. *IEEE Commun Surv
   Tutor* 2013;15(3):1192–1209.
   [doi:10.1109/SURV.2012.110112.00192](https://doi.org/10.1109/SURV.2012.110112.00192)
5. Yang CC, Hsu YL. A review of accelerometry-based wearable motion detectors for physical activity
   monitoring. *Sensors* 2010;10(8):7772–7788. [doi:10.3390/s100807772](https://doi.org/10.3390/s100807772)
6. Shoaib M, Bosch S, Incel OD, Scholten H, Havinga PJM. Fusion of smartphone motion sensors for physical
   activity recognition. *Sensors* 2014;14(6):10146–10176.
   [doi:10.3390/s140610146](https://doi.org/10.3390/s140610146)
7. Preece SJ, Goulermas JY, Kenney LPJ, Howard D. A comparison of feature extraction methods for the
   classification of dynamic activities from accelerometer data. *IEEE Trans Biomed Eng*
   2009;56(3):871–879. [doi:10.1109/TBME.2008.2006190](https://doi.org/10.1109/TBME.2008.2006190)
8. Dehghani A, Sarbishei O, Glatard T, Shihab E. A quantitative comparison of overlapping and
   non-overlapping sliding windows for human activity recognition using inertial sensors. *Sensors*
   2019;19(22):5026. [doi:10.3390/s19225026](https://doi.org/10.3390/s19225026)
9. Saeb S, Lonini L, Jayaraman A, Mohr DC, Kording KP. The need to approximate the use-case in clinical
   machine learning. *GigaScience* 2017;6(5):gix019.
   [doi:10.1093/gigascience/gix019](https://doi.org/10.1093/gigascience/gix019)
10. Lundberg SM, et al. From local explanations to global understanding with explainable AI for trees. *Nat
    Mach Intell* 2020;2:56–67. [doi:10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9)
11. Tremblay MS, et al. Sedentary Behavior Research Network (SBRN): Terminology Consensus Project process
    and outcome. *Int J Behav Nutr Phys Act* 2017;14:75.
    [doi:10.1186/s12966-017-0525-8](https://doi.org/10.1186/s12966-017-0525-8)
12. Strobl C, et al. Conditional variable importance for random forests. *BMC Bioinformatics* 2008;9:307.
    [doi:10.1186/1471-2105-9-307](https://doi.org/10.1186/1471-2105-9-307)
13. Harris FJ. On the use of windows for harmonic analysis with the discrete Fourier transform. *Proc IEEE*
    1978;66(1):51–83. [doi:10.1109/PROC.1978.10837](https://doi.org/10.1109/PROC.1978.10837)
14. Virtanen P, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat Methods*
    2020;17:261–272. [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)
15. Pedregosa F, et al. Scikit-learn: machine learning in Python. *J Mach Learn Res* 2011;12:2825–2830.

## Author

**Juliet Denman**, Biomedical Engineering and Music, University of Massachusetts Amherst. Interests:
neuroscience, biomechanics and computational modeling.

Related project: [Computational Cardiovascular Modeling Using the Windkessel
Model](https://github.com/jdenman-bme/cardiovascular-windkessel-simulator)

## License

Code: [MIT](LICENSE). The dataset has [its own terms](data/README.md#license).
