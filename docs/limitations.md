# Limitations

## Data

- **Few people.** Thirty adults aged 19 to 48, nine of them in the test set. Older adults, children
  and people with movement disorders are not represented.
- **Few activities.** Six predefined activities, each performed on request. There is no running,
  cycling, housework or transition between postures.
- **One device and position.** One phone model at the waist. Wrist movement is very different, so the
  results should not be assumed to hold for a watch.
- **Controlled setting.** Scripted behavior is cleaner than free-living behavior, where accuracy is
  usually lower.
- **Preprocessed signals.** The authors' filters and gravity separation affect what each feature
  means, especially near 0.3 Hz and above 20 Hz.

## Evaluation

- **Windows are not independent.** Neighbors share half their samples. The effective sample size is
  much closer to the number of people than to the number of windows.
- **Testing on new people is not enough.** The test participants used the same phone, protocol and
  laboratory. Only external data can show whether the model generalizes further.
- **The supplied features were scaled using the test participants.** This may make feature set A look
  slightly better than it should.
- **A well-known test set.** This partition has been public since 2012. General knowledge of what
  works on it may have shaped the choice of models, here as elsewhere.

## Interpretation

- **Importance is not causation.** It shows what a model uses, not what produces a movement.
- **Correlated features share importance.** A feature can matter physically and still score near zero
  because others carry the same information.
- **The sedentary label is a proxy.** Sedentary behavior is defined by posture *and* low energy
  expenditure while awake. The dataset measures only posture. It cannot separate sleep from
  wakeful rest, and standing is not evidence of moderate or vigorous activity.

## Use

- **Accuracy is not clinical utility.** Nothing here was validated in patients or against a clinical
  outcome. The project is not for diagnosis or treatment.
- **Fewer features is not a hardware result.** No power, memory or latency was measured on a
  wearable device.
