# Methodology & Findings

## Research question

Given two videos of the same exercise, can pose-based temporal models estimate their whole-video movement similarity on entirely unseen source-video groups?

The score is a mathematical similarity under a defined pose/angle/DTW representation. It is not clinical correctness, recovery, pain, fatigue, or return-to-play readiness.

## Data

| Dataset | Role | Contents |
|---|---|---|
| UCF101 subset | Primary two-video similarity | 499 clips: BenchPress 160, BodyWeightSquats 112, Lunges 127, PullUps 100 |
| UI-PRMD reduced | Auxiliary correct/incorrect classification | 1,326 sequences, 290,288 frames, 10 subjects and 10 exercises |

UCF101 contains single-view consumer recordings with variable viewpoint, lighting, framing, occlusion, equipment, and background. It has no verified longitudinal rehabilitation pairs or expert similarity labels. Source groups are recording groups, not verified athlete identities.

## Method

### 1. Pose and features

MediaPipe 0.10.35 extracts 33 landmarks per frame. Ten aspect-corrected 2D angles represent the left/right shoulders, elbows, hips, knees, and ankles. Angular velocity uses consecutive valid observations on native timestamps.

Low visibility invalidates only the affected angle. Missing observations remain missing; there is no interpolation or arbitrary resampling. Scaling is fitted on valid training-group observations only.

Full processing decoded **76,020 frames**, detected **67,397**, and encountered zero processing failures. Eight clips had no detection and 93 had low detection. These are perception/acquisition outcomes, not movement-quality judgements.

### 2. Source-disjoint pairs

| Partition | Source groups | Purpose |
|---|---|---|
| Train | g01–g15 | Fit scaling and models |
| Validation | g16–g20 | Select thresholds and checkpoints |
| Test | g21–g25 | Frozen evaluation and app examples |

Unique same-exercise pairs are created after splitting. A source group cannot cross partitions. Clips recur across pairs, so pair counts are not independent sample sizes.

### 3. Whole-video DTW

Dynamic Time Warping aligns movement phases when two people move at different speeds. At each matched frame, distance uses only angles valid in both sequences. A Sakoe–Chiba window of 0.20 limits the alignment path.

\[
\text{similarity}(A,B)=\exp(-\text{normalized DTW distance}).
\]

Higher similarity means lower distance under this representation. Pairs below the quality gates or without a shared-valid-channel path remain visible with missing scores.

### 4. Models

| Model | Role |
|---|---|
| Direct DTW | Constructs the target |
| Mean | Simplest training-set baseline |
| Ridge | Symmetric engineered pair summaries, including angle-distribution differences, coverage, and length ratio |
| GRU | Shared recurrent encoder with gated memory |
| TCN | Shared convolutional encoder with dilated temporal filters |

Both videos pass through the same neural encoder. Absolute-difference and product features feed a symmetric comparison head, so reversing the pair cannot change its score. This is a Siamese-style architecture applied to temporal pose sequences.

## Results

### Transparent DTW

| Metric | Validation | Test |
|---|---:|---:|
| Candidate pairs | 1,193 | 1,154 |
| Computed pairs | 851 | 967 |
| Excluded pairs | 342 (28.7%) | 187 (16.2%) |
| Same-group AUROC | 0.881573 | 0.818987 |
| Balanced accuracy | 0.821014 | 0.746869 |

Same-group discrimination is a proxy sanity check. It can reflect viewpoint, person, background, and recording session as well as movement; it is not clinical ground truth.

### Learned similarity

| Model | MAE ↓ | RMSE ↓ | Spearman ↑ |
|---|---:|---:|---:|
| Mean | 0.1064 | 0.1457 | Undefined |
| Ridge | 0.0653 | 0.0897 | 0.7673 |
| GRU | 0.0627 | 0.0857 | 0.7853 |
| **TCN** | **0.0550** | **0.0708** | **0.8205** |

TCN reduced MAE by 48.3% versus mean and 15.7% versus ridge. Direct DTW has zero approximation error by definition and is not independent validation.

### What the failure analysis showed

- GRU outperformed TCN on PullUps, although TCN was strongest overall.
- Absolute error remained comparatively stable across duration ratios, but ranking weakened for pairs with large duration mismatches.
- The highest-coverage group had the strongest ranking, but error did not improve monotonically with coverage.
- Exercise-specific biases partly cancel in aggregate results.

These observations motivate controlled follow-up experiments; they do not justify selecting per-exercise winners using the test set.

## What features added in each study

The original study compared basic angles with derived ROM, velocity, symmetry, and other descriptors. Basic features performed better in three of four exercises; only Pull-Ups benefited. Derived features therefore did **not** show broad added value.

The refined study deliberately uses a simpler primary representation: joint angles, angular velocity, and validity masks. Ridge still tests hand-engineered pair summaries, while GRU/TCN learn temporal representations directly from the masked angle sequences. A future identical-split experiment is needed to establish whether exercise-specific feature sets add value in the refined pipeline.

## Auxiliary UI-PRMD result

Logistic regression achieved test balanced accuracy **0.936** and AUROC **0.984**, outperforming GRU **0.649** and TCN **0.824** balanced accuracy on the fixed subject holdout. These negative neural results are retained. They concern classification, not the primary UCF101 similarity task.

## Supported conclusions

- The pipeline processes real videos while preserving timing, missingness, and quality failures.
- Shared TCN approximated pose-derived DTW similarity more accurately than mean, ridge, and GRU baselines on unseen UCF101 source groups.
- Performance and failure behavior vary by exercise, duration, and coverage.
- The application exposes real pair predictions and exclusions.

## Limitations and future work

No expert agreement, clinical validity, longitudinal recovery, or generalization to calibrated multi-camera capture has been established. Exercise-specific superiority remains unverified.

Future work should prioritize synchronized visual inspection, controlled model/feature specialization, expert-labelled pairs, longitudinal rehabilitation data, acquisition/estimator comparisons, and source-level uncertainty estimates. Reproduction commands and artifact paths are in [REPRODUCTION.md](REPRODUCTION.md).
