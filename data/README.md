# Training-data pipeline (`data/`)

Generates the labelled per-element dataset that the PyTorch training code (`training/`)
consumes. Everything here is regenerable from seeds; the generated HDF5 and split manifests
are not in the repository (the manifests under `splits/` are). Stage 1
(`generate_ensemble.jl`) runs the Trixi solver for every ensemble member and is the slow part;
stages 2 and 3 are pure HDF5 post-processing.

## Pipeline

```
ic_library.jl ─┐
               ├─▶ 1. generate_ensemble.jl ─▶ ensemble_{dim}d.h5   (features, metric, alpha, meta)
labelling.jl ──┘
                   2. labelling.jl          ─▶ + /labels, /label_disagreement  (in place)
                   3. split.jl              ─▶ splits/split_v1.json, split_leaky_v1.json
```

`ic_library.jl` (randomized IC families) and `labelling.jl` (HG replication, L2 projection,
oscillation metric) are libraries `include`d by stage 1; `labelling.jl` is **also** the
stage-2 driver when run directly.

### 1. Generate the ensemble

```sh
julia --project data/generate_ensemble.jl --dim 1 --nruns 80 --degrees 3,5 \
      --seed 20260831 --out data/generated/
# 2D (optional, heavier):
julia --project data/generate_ensemble.jl --dim 2 --nruns 80 --degrees 3,5 --out data/generated/
```

Each run also executes a 4x-element reference for labelling oscillation metric. Failures are
logged to `data/generated/failures.csv` and skipped (robustness is expected on randomized
data). Self-test of the projection operators (no solver):

```sh
julia --project data/generate_ensemble.jl --self-test
```

### 2. Assign consensus labels (no solver)

```sh
julia --project data/labelling.jl --h5 data/generated/ensemble_1d.h5 --dim 1
```

Applies labelling consensus rule and writes `/labels` and `/label_disagreement` into the
file, plus a calibration sidecar `data/splits/label_calibration_1d.json`:

```
route_ref = (label_raw_metric > threshold)      # fine-reference oscillation route
route_hg  = (alpha_raw > alpha_min)             # HG-fires route (alpha_min = 0.001)
label y            = route_ref AND route_hg
disagreement bit   = route_ref XOR route_hg
```

The threshold is calibrated once (default: Otsu split of the metric distribution, which uses
the metric only and stays independent of the HG route). Override with `--threshold X` or
`--method quantile:0.9`. The chosen value is recorded in the file attributes and the sidecar.
The default threshold should be sanity-checked against the metric distribution before the labels
are used; the value used for the shipped models is in `splits/label_calibration_1d.json`.

### 3. Write the split manifests (no solver)

```sh
julia --project data/split.jl --h5 data/generated/ensemble_1d.h5 --dim 1 \
      --seed 20260824 --val-frac 0.2 --train-degrees 3,5
```

Produces:

- `data/splits/split_v1.json`: the real, **run-level, leakage-safe** split. train/val are
  disjoint random ensembles at degrees 3,5, stratified by IC family. `test_runs` is empty by
  design: the test set is the **named benchmarks** (`test_benchmarks`, degrees 3-7), evaluated
  through `experiments/run_matrix.jl`, never from the randomized ensemble.
- `data/splits/split_leaky_v1.json`: a **deliberate leakage demonstration**.
  `val_runs` is a subset of `train_runs`, so validation elements were seen in training and the
  reported val metrics are meaningless (~99-100%). Clearly flagged; must never select a model.

The split is **by run, never by element**: adjacent time steps of one run are near-duplicates,
so an element-level split leaks. That is exactly what the leaky manifest exists to show.

## HDF5 schema (contract with `training/dataset.py`)

Consumer-visible (h5py / numpy) shapes. HDF5.jl writes the reversed dimension order, so the
Julia side of `/features` is `(10, n)`; h5py sees `(n, 10)`.

| dataset | shape | dtype | written by | notes |
|---|---|---|---|---|
| `/features` | (n, 10) | float32 | stage 1 | feature vector v1 (docs/features.md) |
| `/label_raw_metric` | (n,) | float32 | stage 1 | labelling oscillation metric (continuous) |
| `/alpha_raw` | (n,) | float32 | stage 1 | HG raw alpha, pre-smoothing, post clip |
| `/alpha_smooth` | (n,) | float32 | stage 1 | HG alpha after `apply_smoothing!` |
| `/hg_energy` | (n,) | float32 | stage 1 | HG modal energy E_e |
| `/labels` | (n,) | uint8 | **stage 2** | consensus label y |
| `/label_disagreement` | (n,) | uint8 | **stage 2** | 1 where the two routes disagree |
| `/meta/run_id` | (n,) | int32 | stage 1 | split key (run-level) |
| `/meta/family` | (n,) | int8 | stage 1 | IC family enum (see `family_enum` attr) |
| `/meta/degree` | (n,) | int8 | stage 1 | polynomial degree N |
| `/meta/element` | (n,) | int32 | stage 1 | logical element id |
| `/meta/time_index` | (n,) | int16 | stage 1 | analysis-snapshot index |
| `/meta/boundary` | (n,) | uint8 | stage 1 | 0 for the periodic ensemble |

Root attribute `feature_config_hash == "lsc-features-v1"` (training refuses a mismatch).

> **Schema note.** Stage 1 alone writes `/label_raw_metric` (continuous) but **not** `/labels`
> / `/label_disagreement`, which `training/dataset.py` requires. Stage 2 (`labelling.jl`) adds
> them. Always run stage 2 before training, or the loader raises `KeyError: /labels`. The
> synthetic smoke generator `training/make_synthetic_data.py` writes `/labels` directly (it has
> no metric stage), so its output matches the post-stage-2 schema.

## Expected sizes

Per 1D run: `ncells * nsnap` samples (default `128 * 100 = 12,800`). The ensemble behind the
shipped models was made with `--nruns 80 --degrees 3,5 --seed 20260831` (Trixi 0.17.5): 74 runs
succeeded and 6 failed with `DtNaN` on the coarse integration, which gives 947,200 samples. The
training split holds 755,200 of them, from which Model A's balanced training set keeps 38,260 and
Model B uses all 755,200 (see `training/runs/*/metrics.json`). Positives (troubled elements) are the minority class,
so training uses class-weighted BCE and negative undersampling (`pos_neg_ratio`). The 2D
ensemble (32^2 elements) is optional and heavier; keep `--nruns` modest.

## Known limitations

- The standard ensemble is fully periodic, so `/meta/boundary` is 0 everywhere: boundary-element
  behaviour is not represented in the v1 training set (see `ic_library.jl` header).
- Family enum integers are frozen (`ic_library.jl` `FAMILY_NAMES`); never renumber, only append.
