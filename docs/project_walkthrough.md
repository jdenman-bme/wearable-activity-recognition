# Project walkthrough

A guide to how this project works and why, written so that you can explain any part of it in an
interview. It assumes introductory Python, statistics and physiology.

1. [The project in one minute](#1-the-project-in-one-minute)
2. [What each file does](#2-what-each-file-does)
3. [Sensors and data](#3-sensors-and-data)
4. [From signals to features](#4-from-signals-to-features)
5. [The models](#5-the-models)
6. [Testing on new people](#6-testing-on-new-people)
7. [Reading the scores](#7-reading-the-scores)
8. [Explaining the model](#8-explaining-the-model)
9. [Sensor and sedentary analyses](#9-sensor-and-sedentary-analyses)
10. [The Streamlit app](#10-the-streamlit-app)
11. [What the results mean](#11-what-the-results-mean)
12. [Design decisions](#12-design-decisions)
13. [What to improve next](#13-what-to-improve-next)
14. [Twenty interview questions](#14-twenty-interview-questions)
15. [Five programming exercises](#15-five-programming-exercises)

## 1. The project in one minute

A phone worn at the waist records acceleration and rotation. The recordings are cut into 2.56-second
windows. Each window becomes a row of numbers (features), and a classifier learns which patterns go
with walking, climbing stairs, sitting, standing or lying. The key question is how well this works
**for people the model has never seen**, so every split in the project is made by person.

```
signals (9 channels × 128 samples) → features (252 numbers) → pipeline → activity
```

## 2. What each file does

| File | Purpose |
|---|---|
| `src/wearable_har/config.py` | Paths, sampling rate, activity names, colors, random seed |
| `data_loader.py` | Reads the text files, names the features, checks shapes and missing values |
| `signal_processing.py` | Magnitude, gravity component, power spectrum |
| `feature_extraction.py` | Turns each window into 252 features |
| `preprocessing.py` | Steps that learn from data: imputation, scaling, feature selection, PCA |
| `models.py` | The six classifiers and the settings to try |
| `training.py` | Participant-grouped folds, tuning, model selection |
| `evaluation.py` | Metrics, confusion matrices, participant bootstrap |
| `sensor_analysis.py` | Sorts features by the sensor they came from |
| `sedentary_analysis.py` | Two-class labels and metrics |
| `explainability.py` | Permutation importance and SHAP |
| `visualization.py` | All Matplotlib figures |
| `scripts/download_data.py` | Downloads the dataset and checks its hash |
| `scripts/train_models.py` | Tunes and selects models; never loads the test set |
| `scripts/run_evaluation.py` | Scores the selected models on the test set |
| `scripts/generate_figures.py` | Draws the figures from saved results |
| `app.py` | The dashboard |

To trace one window through the code, read `load_partition`, then `extract_features`, then
`build_pipeline`, then `tune`.

## 3. Sensors and data

**Accelerometer.** Inside the chip, a tiny mass hangs on silicon springs. Acceleration moves the mass
and changes a capacitance, which is converted to g. The mass also responds to gravity: a phone lying
still reads 1 g, not 0. (Strictly, it measures *specific force*, everything except free fall.) That
makes an accelerometer useful even without movement, because the direction of the 1 g shows how the
phone is tilted.

**Gyroscope.** A vibrating mass is pushed sideways by the Coriolis effect when the chip rotates. The
push is proportional to angular velocity, in rad/s. A gyroscope does not sense
gravity, so it cannot measure tilt directly. In still postures it picks up only small movements such as
body sway.

**Collection.** Thirty adults aged 19 to 48 wore a Samsung Galaxy S II on the waist and performed six
activities, recorded at 50 Hz. Labels came from video. The authors filtered the signals, separated
gravity and cut the windows. They assigned 21 people to training and 9 to testing.

**In the code**, the signals are one array of shape `(windows, 9, 128)`:

| Channels | Contents | Unit |
|---|---|---|
| 0–2 | total acceleration x, y, z | g |
| 3–5 | body acceleration x, y, z (gravity removed) | g |
| 6–8 | angular velocity x, y, z | rad/s |

## 4. From signals to features

### Magnitude

$$A = \sqrt{A_x^2 + A_y^2 + A_z^2}$$

*Example.* $A = (0.9, 0.3, 0.3)$ g gives $\sqrt{0.81 + 0.09 + 0.09} = 0.995$ g. Turning the phone
changes the three parts but not the length of the vector.

### Time-domain features

Take the four samples $x = [1, 3, 1, 3]$.

- Mean: $8/4 = 2$.
- Variance: each sample is 1 away from the mean, so $\sigma^2 = 1$ and $\sigma = 1$.
- RMS: $\sqrt{(1 + 9 + 1 + 9)/4} = \sqrt{5} = 2.24$. In general $\text{RMS}^2 = \bar{x}^2 + \sigma^2$,
  here $4 + 1 = 5$.
- Zero-crossing rate: after subtracting the mean the signal is $[-1, 1, -1, 1]$. The sign changes on
  all 3 steps, so the rate is 1.
- Excess kurtosis: $1/1^2 - 3 = -2$, the lowest possible value, because there are no outliers at all.

### The Fourier transform and power spectrum

Any window can be written as a sum of sine waves. The fast Fourier transform (FFT) finds how much of
each is present by comparing the signal with a wave at each frequency:

$$X_k = \sum_{n=0}^{N-1} x_n \, e^{-2\pi i k n / N}, \qquad f_k = \frac{k f_s}{N}$$

If the signal has a rhythm at $f_k$, the products line up and add to a large number. If not, they
cancel. Squaring and scaling $|X_k|$ gives the power spectral density.

*Example.* $f_s = 50$ Hz and $N = 128$, so the bins are $50/128 = 0.39$ Hz apart. Someone taking 1.9
steps per second has a peak near $k = 1.9/0.39 \approx 5$, at 1.95 Hz. A cadence of 2.0 steps per second
lands in the same bin. That is the price of short windows: resolution is $1/T$, and $T$ is only 2.56 s.

Two details worth knowing:

- **The mean is removed first.** Otherwise gravity would swamp the spectrum at 0 Hz.
- **A Hann window tapers the ends to zero.** The FFT treats the window as if it repeated forever. A
  mismatch between the two ends looks like a jump and spreads power across bins (leakage). Tapering
  reduces this but widens each peak.

### Frequency features

With $p_k$ the share of power in bin $k$, spectral entropy is $-\sum p_k \log_2 p_k / \log_2 K$.

*Example.* With four bins, all the power in one bin gives 0, a pure rhythm. Equal power in all four
gives $-4 \times \tfrac14 \log_2 \tfrac14 / \log_2 4 = 2/2 = 1$, which is noise. Walking scores low and
standing scores high.

## 5. The models

**Why scale?** KNN measures distances. If one feature runs from 0 to 200 and another from 0 to 0.1, the
first decides everything. Standardizing, $z = (x - \mu)/\sigma$, puts them on equal terms. It also helps
logistic regression and SVMs, whose penalties treat all weights alike. Trees split one feature at a
time, so scaling does not affect them.

**Dummy.** Always predicts the commonest class. It shows what a useless model scores.

**Logistic regression.** Each activity gets a weighted sum of the features, $s_c = w_c \cdot x + b_c$.
The softmax turns the sums into probabilities, $P(c) = e^{s_c} / \sum_j e^{s_j}$. Training picks weights
that make the true labels likely, with a penalty on large weights. Smaller `C` means a stronger penalty.
*Example:* scores of 2, 1 and 0 become probabilities of 0.67, 0.24 and 0.09.

**K-nearest neighbors.** Finds the *k* most similar training windows and takes a vote. Nothing is
learned in advance, so prediction is slow. With hundreds of features, distances become less
informative.

**Random forest.** Builds hundreds of decision trees, each on a random sample of windows and with a
random subset of features at each split, and averages their votes. Single trees overfit in different
ways, and averaging cancels much of that.

**Support vector machine.** Finds the boundary with the widest margin between two classes; six
activities need one boundary per pair. Only the windows nearest a boundary (the support vectors)
matter. The RBF kernel allows curved boundaries.

**Gradient boosting.** Builds small trees one after another, each correcting the errors left by the
ones before. The learning rate limits how much each tree can change. Forests average independent
trees; boosting adds dependent ones.

## 6. Testing on new people

### How leakage happens

Consecutive windows overlap by half, so window 10 and window 11 share 64 samples. In a random split,
one could be in training and the other in testing. The model has then seen half of the test window.
Even without overlap, a person's gait and phone position repeat in all their windows. A random split
answers "can it recognize more data from *these* people?" The useful question is "does it work for
*someone new*?"

Leakage also enters through preprocessing. If the mean and standard deviation for scaling come from
all the data, the test set has influenced training. Selecting features on all the data is worse: with
enough noise features, some will match the labels by chance.

### Grouped cross-validation

The 21 training participants are divided into five groups. Each group takes one turn as validation data
while the model trains on the others:

```
Fold 1:  [validate] [ train ] [ train ] [ train ] [ train ]
Fold 2:  [ train ] [validate] [ train ] [ train ] [ train ]
...each block is a set of whole participants
```

`StratifiedGroupKFold` keeps people whole and the mix of activities similar. The mean of the five scores
ranks the models; their standard deviation shows how much the score depends on who is in the fold.

Because scaling and selection are steps in a `Pipeline`, scikit-learn refits them in every fold without
seeing the validation people.

### The final test

The nine test participants are used once, after everything is chosen. If you try many models on the
test set and keep the best, its score becomes too optimistic, just as the best of many coin-flippers
looks skilled.

## 7. Reading the scores

A small confusion matrix, with true classes in rows:

| | Predicted sit | Predicted stand |
|---|---|---|
| **Sit** | 80 | 20 |
| **Stand** | 10 | 90 |

- Accuracy: $(80 + 90)/200 = 0.85$.
- Recall for sitting: $80/100 = 0.80$. *Of the real sitting windows, how many were found?*
- Precision for sitting: $80/90 = 0.89$. *Of the windows called sitting, how many were right?*
- F1 for sitting: $2 \times 80 / (2 \times 80 + 10 + 20) = 0.84$.
- Balanced accuracy: the mean recall, $(0.80 + 0.90)/2 = 0.85$.

The diagonal holds correct answers, and everything else shows *which* mistakes were made. **Macro F1**
averages F1 over the activities, so a rare activity counts as much as a common one.

**Bootstrap interval.** Draw nine test participants with replacement, so some appear twice and some not
at all, and recompute the score. After 5,000 repeats, the middle 95% of scores is the interval. Whole
people are drawn because windows from one person resemble each other. Drawing windows would pretend
there are 2,947 independent observations and give an interval that is much too narrow.

## 8. Explaining the model

**Permutation importance.** Shuffle one column of the test data and see how far macro F1 falls. If it
drops from 0.95 to 0.90, the importance is 0.05. Repeating with ten shuffles gives a spread. The catch
is correlation: if feature A is shuffled but its near-copy B is not, the model can still use B, and both
look unimportant. Shuffling all features from one signal together avoids this.

**SHAP.** Based on the Shapley value from game theory, which divides a payout fairly among players. Here
the players are features and the payout is the prediction minus the average prediction. A feature's
value is its average effect over every order in which features could be added.

*Example with two features.* The average output is 0.20. Knowing only A gives 0.50, only B gives 0.30 and
both give 0.80. A contributes $0.50 - 0.20 = 0.30$ if added first and $0.80 - 0.30 = 0.50$ if added
second, so its SHAP value is 0.40. B gets $(0.10 + 0.30)/2 = 0.20$. Together $0.20 + 0.40 + 0.20 = 0.80$,
the prediction. The values always add up like this, and a test in this project checks it.

With six activities, every feature has six SHAP values per window, one for each activity. That is why
the array has shape `(windows, features, 6)`.

Neither method shows cause. They describe what the model uses.

## 9. Sensor and sedentary analyses

**Sensors.** `feature_modality` reads each feature's name and decides which sensor it needs. The same
models, grids and folds are then run on accelerometer features, gyroscope features and both. The
comparison uses a *paired* bootstrap: each resample scores both models on the same people, so
differences between people cancel out.

**Sedentary proxy.** Sitting and lying become 1; standing and walking become 0. The formal definition of
sedentary behavior is any *waking* behavior at 1.5 METs or less while sitting, reclining or lying. (One
MET is resting energy use.) The dataset has no energy measurement and does not separate sleep from rest,
so this is a **posture proxy**. Always say so in an interview.

- Sensitivity: the share of sedentary windows found. Specificity: the share of the others left alone.
- The ROC curve shows sensitivity against the false positive rate at every threshold. Its area (AUC) is
  the chance that a random sedentary window scores higher than a random non-sedentary one.
- The precision-recall curve is more informative when positives are rare. Here they are not.

## 10. The Streamlit app

Streamlit reruns `app.py` from top to bottom whenever a control changes. `@st.cache_data` and
`@st.cache_resource` keep loaded tables, data and models between reruns. Most tabs read files from
`results/`, so the numbers match the documentation. Two tabs need the downloaded dataset, and the
prediction tab also needs the trained model. If either is missing, the tab says which command to run.

There is no file upload. The model expects this dataset's filtering, axes and phone position, and
anything else would get a confident but meaningless answer.

## 11. What the results mean

**The final model is a linear SVM on the 561 supplied features.** It had the best grouped
cross-validation macro F1 (0.937 ± 0.039). On nine unseen people it reached 96.2% accuracy, with a 95%
interval of 93.9% to 98.0%.

**The ranking is not certain.** Logistic regression (0.935) and gradient boosting (0.933) were nearly as
good, and the spread between folds is much larger than those gaps. The honest statement is "several
models work about equally well".

**Sitting and standing are the hard pair.** They account for 71 of the 113 test errors. The trunk is close
to upright in both. Lying down was never missed, because gravity moves to a different axis. Moving and
still activities were confused only twice in 2,947 windows.

**The two sensors complement each other.** The accelerometer alone scored 90.6%, the gyroscope alone 81.2%
and both 96.2%. The gain over the accelerometer was 5.6 points (95% interval 2.8 to 8.8). It came from two
places:

- *Walking types.* Mix-ups among the three fell from 112 to 40.
- *Sitting and standing.* Mix-ups fell from 164 to 71. This is surprising, since both are still. The data
  suggest why: rotation about the x axis varied more in standing than in sitting for **all 21** training
  participants, by a median factor of 2.6. That fits normal postural sway. For this pair the gyroscope
  alone made fewer mistakes (90) than the accelerometer alone.

**Fewer features cost a little.** With 100 of the 561 features, cross-validated macro F1 was 0.924 against
0.935. With 25 it was 0.880.

**The project's own features came close.** The best model on them was gradient boosting, at 93.8% on the
test set, against 96.2%. Part of the gap may come from the supplied features having been scaled with the
test participants, but the design cannot show how much.

**People differ more than models do.** Test accuracy ranged from 89.5% to 99.2% across people. When each
training participant was left out in turn, participant 14 reached only 71.5%. Their phone was tilted about
20° away from the typical position when standing, the most of any training participant. That may explain
much of it, though one person cannot prove it. This is a good
example of what a single average hides.

**A caution about importance.** SHAP ranks the median acceleration magnitude highly for standing. At rest
that is just gravity, about 1.02 g when sitting and 1.03 g when standing. Posture should not change the
strength of gravity, so the difference probably reflects sensor calibration along each axis. It may not
hold for another phone. A model can be accurate for reasons that do not transfer.

## 12. Design decisions

| Decision | Reason |
|---|---|
| Split by person everywhere | It is the only split that answers "does it work for someone new?" |
| Macro F1 for selection | Activities count equally, and it penalizes both misses and false alarms |
| Small grids | With 21 people, a big search would fit noise in the folds |
| No extra filtering | The authors already filtered at 20 Hz; repeating it would distort window edges |
| Two feature sets | The supplied one is a benchmark; the project's own has physical units and no scaling leak |
| SHAP on this project's features | "0.95 g on the x axis" can be interpreted; a value scaled to [-1, 1] cannot |
| Training script cannot see the test set | Good intentions are not a safeguard; a test enforces it |
| Bootstrap by participant | Windows from one person are not independent |
| No neural network | Raw-signal deep learning needs more people to be tested fairly, and the simpler models come first |

## 13. What to improve next

Good projects to do independently, easiest first:

1. Add one feature, such as jerk (the rate of change of acceleration), and see whether sitting and
   standing separate better.
2. Smooth predictions over time. A person rarely stands for only 1.28 s between two sitting windows,
   so a majority vote over neighbors should help.
3. Compare Hann, rectangular and Welch spectra on the same windows.
4. Test the trained model on another waist-worn dataset. This is the most important scientific step.
5. Build a small one-dimensional convolutional network on the raw windows, using the same folds.

## 14. Twenty interview questions

**1. What does the project do?**
It classifies six activities from a waist-worn accelerometer and gyroscope and measures how well that
works for people who were not in the training data.

**2. Why split by participant and not at random?**
Windows overlap by half, and each person has a characteristic gait. A random split puts near-copies in
both sets and rewards recognizing the person.

**3. What does an accelerometer read when it is still?**
1 g, because it senses the support force that opposes gravity. The split between axes gives its tilt.

**4. Why are sitting and standing hard to tell apart?**
Both are still, and the trunk is upright in both, so a waist sensor sees almost the same gravity
direction and very little movement. A thigh sensor would turn by about 90°.

**5. What does the gyroscope add?**
It raised test accuracy from 90.6% to 96.2%. It separates types of walking through trunk rotation. It also
helped tell sitting from standing, probably because people sway more when they stand.

**6. Why is frequency resolution limited here?**
Resolution is one over the window length: 1/2.56 s = 0.39 Hz. Longer windows sharpen it but respond more
slowly and may mix two activities.

**7. Why use a Hann window?**
Cutting a signal abruptly spreads power into neighboring frequencies. Tapering the ends reduces that, at
the cost of a wider peak.

**8. What is the highest frequency you can measure?**
Half the sampling rate, 25 Hz. The authors' 20 Hz filter makes the useful limit 20 Hz.

**9. Why did you not filter the signals again?**
They had already been filtered and cut. Filtering 128-sample pieces adds edge effects and removes
nothing new.

**10. How did you prevent data leakage?**
Official participant split, participant-grouped folds, every learned step inside the pipeline, and a
training script that never loads the test set. Tests check each of these.

**11. Is there any leakage left?**
Yes, a little. The authors scaled their 561 features using all 30 participants. I found this by
checking which partition reached the -1 and 1 limits. My own features do not have the problem.

**12. Why macro F1 and not accuracy?**
It weights the six activities equally. The classes here are nearly balanced, so the two agree closely,
but macro F1 stays honest if that changes.

**13. How did you choose the final model?**
Highest mean macro F1 in five-fold grouped cross-validation on the training participants. Test scores
played no part.

**14. How certain are the results?**
Only nine people are in the test set. I resampled participants to get intervals, and I treat even those
as rough.

**15. What is the difference between a random forest and gradient boosting?**
A forest averages many independent trees, which reduces variance. Boosting adds trees in sequence, each
correcting earlier errors, which reduces bias.

**16. Why can permutation importance mislead?**
When features are correlated, shuffling one leaves its near-copies intact, so all of them look
unimportant. I also shuffled whole signals together.

**17. What does a SHAP value mean?**
How much one feature moved one prediction away from the average, averaged over all orders of adding
features. The values sum to the prediction. They describe the model, not cause and effect.

**18. Can this measure sedentary behavior?**
Not directly. The definition also needs low energy expenditure while awake. Mine is a posture proxy.

**19. Would this work on a smartwatch?**
Not without retraining and new validation. The wrist moves very differently from the waist.

**20. What would you need before using this clinically?**
External data from the intended patients, free-living recordings, a clinical outcome to compare with,
and regulatory review. High accuracy in the lab is only a first step.

## 15. Five programming exercises

Work in a branch, and run `pytest` after each one.

1. **Add a feature.** In `time_features`, add `"energy"`, the mean of the squared samples. Test it on
   `[3, -3, 3, -3]`, where the answer is 9. Which existing feature already carries this information?
   (`tests/test_feature_extraction.py` also checks the total number of features, so update that count.)
2. **Find your cadence.** Write `step_frequency(window)`, which returns the strongest frequency between 1
   and 3 Hz in the total acceleration magnitude. Use `sensor_magnitude` and `power_spectrum`. Compare its
   median for walking, upstairs and downstairs.
3. **Show the leak.** Cross-validate logistic regression twice on the training data, once with
   `make_cv()` and once with scikit-learn's `KFold(5, shuffle=True)`. How much higher is the random
   split, and why is it wrong?
4. **Smooth the predictions.** Read `results/test_predictions.csv`. Replace each prediction with the
   majority of itself and its two neighbors from the same participant. Does accuracy rise? Why would
   this be harder with real, unscripted behavior?
5. **Build a confusion matrix by hand.** Using only NumPy, write `my_confusion(y_true, y_pred)`, then
   compute recall and precision from it. Check your answers against `per_class_metrics`.
