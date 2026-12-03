# Original versus Refined

The refined implementation preserves the original thesis’s movement-comparison direction while changing the temporal unit, data controls, and modelling contract. It answers a related but different primary question.

| Aspect | Original study | Refined implementation |
|---|---|---|
| Main question | How does movement degradation change across short parts of an exercise? | How similar are two complete performances of the same exercise? |
| Temporal unit | Overlapping 30-frame windows, stride 10 | Complete variable-length videos |
| Preprocessing | Fixed 30 FPS representation and interpolation | Native timing, explicit missing values, and per-angle masks |
| Features | Basic angles versus derived ROM, velocity, symmetry, and descriptors | Ten joint angles, angular velocity, validity masks; engineered pair summaries only for ridge |
| Target | Window-level DTW degradation | Whole-video `exp(-normalized DTW distance)` |
| Models | Exercise-specific TensorFlow/Keras Conv1D/GRU/LSTM experiments | Shared PyTorch GRU/TCN plus direct DTW, mean, and ridge |
| Pair handling | Window-level regression | Siamese-style shared encoders and a symmetric pair head |
| Data separation | Overlapping windows created leakage risks | Source groups separated before pairs; training-only preprocessing |
| Evaluation | MAE/R² by exercise and feature set | MAE, RMSE, ranking, calibration, exclusions, and failure strata |
| Application | Notebooks, metrics, and plots | Reproducible pipeline and two-video Streamlit explorer |

## Why the approaches differ

Fixed windows can describe how deviation changes during an exercise, but overlapping train/test windows can share most of their frames. They also fragment the complete movement. Whole-video comparison avoids that particular leakage path and asks the pair-level similarity question directly.

Interpolation creates a guessed value when a landmark disappears. Validity masks instead communicate that the observation is unknown. DTW and the models can then ignore affected angles rather than treating guesses as measurements.

## What the feature results mean

Original basic angles outperformed the expanded feature set for Squat, Bench Press, and Lunges. Derived features improved Pull-Ups only. More features therefore did not automatically mean more useful information; additional descriptors can add noise when pose quality is weak.

The refined pipeline begins with a consistent angle representation and explicit quality information. Whether exercise-specific angles or derived features improve the refined models remains a separate controlled experiment.

## Numerical comparison boundary

Original MAE/R² values describe window-level degradation regression. Refined MAE/RMSE/Spearman values describe whole-video DTW-similarity approximation on a different evaluation contract. Lower numbers across those tables do not demonstrate that one approach is clinically or experimentally superior.

The original saved results CSV contains eight Conv1D→GRU experiments across four exercises and two feature sets. The thesis title retains the broader LSTM/GRU research lineage; the refined primary models are GRU and TCN.

## Exercise specialization

The original study trained separate models per exercise. The refined study established shared models first. GRU’s stronger PullUps result motivates a shared-versus-specialized comparison, but does not prove specialization is superior.

A fair follow-up requires identical clips, splits, candidates, exclusions, and comparable training budgets, with validation-only selection and one frozen test evaluation.

## Evidence boundary

Both implementations concern movement analysis. The available data do not establish clinical correctness, injury status, recovery, pain, fatigue, return-to-play readiness, expert agreement, or performance under calibrated multi-camera capture. Original notebooks, results, and the thesis remain preserved as the historical research record.
