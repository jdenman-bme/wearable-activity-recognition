# Dataset

**Human Activity Recognition Using Smartphones**, version 1.0. UCI Machine Learning
Repository, [doi:10.24432/C54S4K](https://doi.org/10.24432/C54S4K).

The dataset is not stored in this repository. To download and check it (58 MB, 290 MB unpacked):

```
python scripts/download_data.py
```

The script compares the archive with a recorded SHA-256 hash, then unpacks it to
`data/raw/UCI HAR Dataset/`. Parsed copies are cached in `data/processed/`. Git ignores both.
If the script cannot reach UCI, download the archive from the DOI page and unzip it to that path.

## Contents, checked against the files

| Item | Value |
|---|---|
| Participants | 30 adults aged 19 to 48; 21 in training, 9 in test, none in both |
| Test participants | 2, 4, 9, 10, 12, 13, 18, 20, 24 |
| Windows | 10,299: 7,352 training and 2,947 test |
| Window | 128 samples at 50 Hz (2.56 s), overlapping the next by 50% |
| Activities | walking, walking upstairs, walking downstairs, sitting, standing, laying |
| Device | Samsung Galaxy S II worn at the waist |
| Missing values, duplicate rows | none |

| File | Contents | Unit |
|---|---|---|
| `Inertial Signals/total_acc_*` | Acceleration including gravity | g |
| `Inertial Signals/body_acc_*` | Total acceleration minus estimated gravity | g |
| `Inertial Signals/body_gyro_*` | Angular velocity | rad/s |
| `X_*.txt` | 561 features | none: scaled to [-1, 1] |
| `y_*.txt`, `subject_*.txt` | Activity code 1 to 6, participant ID 1 to 30 | |

## Points to know before using it

- **The inertial signals are not raw.** The authors applied a median filter and a third-order
  Butterworth low-pass filter at 20 Hz, then separated gravity with a 0.3 Hz low-pass filter.
- **The 561 features have no physical units.** They were scaled to [-1, 1], and the scaling
  limits were not published.
- **That scaling used the test participants.** Some features reach -1 or 1 only in the test
  partition, so the limits came from all 30 people. `scripts/run_evaluation.py` counts them.
- **42 feature names appear three times.** The `bandsEnergy` names lack an axis. The loader adds
  X, Y and Z in file order, which is an inference.

## License

The UCI page lists the dataset under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The README inside the archive is
older and says that commercial use is prohibited. Check with the authors before any commercial use.
Publications must cite:

> Anguita D, Ghio A, Oneto L, Parra X, Reyes-Ortiz JL. A Public Domain Dataset for Human Activity
> Recognition Using Smartphones. ESANN 2013, Bruges, Belgium.
