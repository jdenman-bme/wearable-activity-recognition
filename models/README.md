# Trained models

Git ignores the `.joblib` files here. To create them:

```
python scripts/download_data.py
python scripts/train_models.py
```

| File | Pipeline |
|---|---|
| `<config>_<model>.joblib` | Six classifiers on the `supplied` or `extracted` features |
| `modality_<config>_<sensor>.joblib` | Best model for the accelerometer, gyroscope or both |
| `reduced_<config>.joblib` | Smallest feature set within one standard error of the best |
| `sedentary.joblib` | Binary sedentary-posture proxy |

`results/final_model.json` names the selected activity model.

**Only open model files you trained yourself.** Joblib uses pickle, which can run any code when a
file is loaded. Files also may not load under a different scikit-learn version.
