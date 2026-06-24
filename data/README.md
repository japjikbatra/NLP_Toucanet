# Data Contract

The original dataset and per-clip embeddings are intentionally excluded from
this repository. Together they occupy more than 700 MB, and the source data is
specific to the original study.

## Expected Layout

Place both inputs at the repository root:

```text
bioacoustics_dataset.csv
raw_segments_per_clip/
|-- Audio_Moth_1_YYYYMMDD_HHMMSS.npz
|-- Audio_Moth_2_YYYYMMDD_HHMMSS.npz
`-- ...
```

## Required CSV Columns

The core classifier expects:

| Group | Columns |
| --- | --- |
| Identifier | `clip_name` |
| Acoustic | `Spectral Centroid`, `Zero Crossing Rate` |
| Numeric environment | `Temperature`, `Windspeed`, `Precipitation`, `Humidity` |
| Categorical environment | `Weathercode`, `Weather Desc`, `Time Of Day` |
| Label proxy | `Sim Type` |
| Time | one of `Datetime`, `Timestamp Local`, `Timestamp UTC`, or `Timestamp` |

The binary label rule used in the experiments is:

- blank or `[]` in `Sim Type`: human absent
- any other value in `Sim Type`: human present

## Embedding Files

Each `.npz` file must:

- share its filename stem with the corresponding `.wav` value in `clip_name`
- contain an array named `segments`
- store `segments` as a two-dimensional array shaped
  `(number_of_segments, embedding_dimension)`

Non-finite embedding rows are removed before clip-level pooling.

## Public Release Guidance

Before publishing a derived dataset, review its license, location metadata,
timestamps, annotation provenance, and any restrictions associated with the
recordings. A small synthetic example is preferable when the original data
cannot be redistributed.
