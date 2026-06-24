# Human Presence Detection in Bioacoustic Soundscapes

This project explores whether human presence can be detected from AudioMoth
soundscape recordings by combining acoustic measurements, environmental
context, learned audio embeddings, chronological sequence features, and
lightweight model ensembles.

The public repository is intentionally compact. It contains the modeling code,
representative results, and data specifications, while excluding more than
700 MB of raw tables, per-clip embeddings, model binaries, and exhaustive
grid-search artifacts.

![Model comparison](results/figures/weighted_ensemble_comparison.svg)

## Project Goal

Human-associated events are rare in the collected soundscape data. The central
question is therefore not simply whether a model can achieve high accuracy,
but whether it can recover rare positive events without generating too many
false alarms.

The project treats a populated `Sim Type` field as a human-presence proxy and
evaluates models with precision, recall, F1, balanced accuracy, ROC-AUC, and
PR-AUC. Accuracy is reported but is not used as the main measure because of
the severe class imbalance.

## Dataset

The working dataset contains:

- 631,321 metadata rows in the full CSV
- 108,855 clips with matching learned audio embeddings
- 786 positive clips among the matched embeddings, about 0.72%
- six AudioMoth recorders
- acoustic, weather, time-of-day, and embedding features

For the main sequence experiment, clips are sorted chronologically within each
recorder and grouped into non-overlapping blocks of 50. This produces 2,174
sequence examples, including 40 positive sequences.

The source CSV and embedding files are not included because they exceed normal
GitHub size limits and are specific to the original study. See
[`data/README.md`](data/README.md) for the expected schema.

## Modeling Pipeline

1. Read acoustic and environmental metadata.
2. Match each CSV record to its per-clip embedding.
3. Reduce embedding dimensionality with PCA.
4. Fit a diagonal Gaussian mixture model to derive latent sound-state
   probabilities.
5. Aggregate chronologically adjacent clips into fixed-length sequences.
6. Combine sound states, embedding statistics, weather, and time features.
7. Balance the training split and fit logistic, gradient-boosted tree, random
   forest, and ensemble models.
8. Repeat evaluation across six random seeds.

Most of the pipeline is implemented directly with NumPy, including PCA,
diagonal GMM fitting, logistic regression, gradient boosting, and random
forest components.

## Results

Mean held-out metrics across seeds `0, 1, 2, 3, 4, 42`:

| Model | ROC-AUC | PR-AUC | Balanced accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50-clip logistic | 0.889 | 0.370 | 0.769 | 0.297 | 0.562 | 0.383 |
| 50-clip gradient boosting | 0.937 | 0.309 | 0.718 | 0.295 | 0.458 | 0.349 |
| Mean multi-scale ensemble | 0.954 | 0.313 | 0.699 | 0.283 | 0.417 | 0.325 |
| Fixed weighted ensemble | **0.959** | **0.397** | **0.797** | 0.284 | **0.625** | **0.389** |
| Train-selected weight grid | 0.956 | 0.386 | 0.729 | **0.298** | 0.479 | 0.366 |

The fixed weighted ensemble combines 50-clip logistic regression, gradient
boosting, random forest, and a small 75-clip logistic component.

Detailed values are available in
[`results/metrics/benchmark_summary.csv`](results/metrics/benchmark_summary.csv).

## Main Findings

- Chronological aggregation substantially improved rare-event detection over
  clip-level classification.
- A 50-clip context produced the best mean F1 in the sequence-length sweep.
- Weighted model blending improved ROC-AUC and recall, but precision remained
  limited by the low positive-event rate.
- Embedding n-gram features did not improve the 50-clip baseline, an important
  negative result that argues for simpler aggregate sequence features.
- Selecting ensemble weights on balanced training folds did not beat the
  fixed blend on held-out data.

![Sequence length comparison](results/figures/sequence_length_metrics.svg)

## Repository Structure

```text
.
|-- README.md
|-- requirements.txt
|-- data/
|   `-- README.md
|-- src/
|   |-- train_sound_state_env_classifier.py
|   |-- sequence_length_sweep.py
|   |-- pca_sweep_sequence50.py
|   |-- compare_logistic_gradient_boosting.py
|   |-- ensemble_sequence_models.py
|   |-- embedding_ngram_sequence50.py
|   `-- weighted_ensemble.py
`-- results/
    |-- figures/
    `-- metrics/
```

## Reproducing the Core Experiment

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the private inputs at the repository root:

```text
bioacoustics_dataset.csv
raw_segments_per_clip/
```

Run the 50-clip classifier:

```bash
python src/train_sound_state_env_classifier.py \
  --csv bioacoustics_dataset.csv \
  --embedding_dir raw_segments_per_clip \
  --sequence_group_size 50 \
  --out_dir outputs/sequence50
```

Run the experiment suites:

```bash
python src/sequence_length_sweep.py
python src/pca_sweep_sequence50.py
python src/compare_logistic_gradient_boosting.py
python src/ensemble_sequence_models.py
python src/embedding_ngram_sequence50.py
python src/weighted_ensemble.py
```

## Limitations

- The label is a proxy derived from `Sim Type`, not a separately adjudicated
  human-presence annotation.
- Only 40 of the 2,174 sequence examples are positive, leaving eight positive
  examples in each typical test split.
- Current evaluation uses repeated stratified splits. Grouped temporal splits
  by recorder and day would provide a stronger test of deployment
  generalization.
- Results are exploratory and should not be treated as a production-ready
  monitoring system.

## Suggested Citation

If you build on this work, cite the repository URL and the commit hash used for
your analysis.

https://github.com/Tiff-Hu/Bioacoustics 
fac3f2c6b6ad5604103cdf69b9f3eb0712fdbb7a
