# PASO: source code and archived paper experiments

This repository contains the PASO implementation and the archived experiments of
the originally submitted manuscript for MIT, TJU, and XJTU.

## Revised code and archived runs

`PASO_no_spline/` holds the code used for the revised manuscript. The executable
code is identical to the version that produced all revision runs; only headings in
`REVISION_CHANGES.md` and one comment in the test file were edited afterwards. The
source fingerprint stored in the revision runs (`28ce6fc990d4...`) covers these two
files as well and therefore differs from a fingerprint computed on this tree. The
model architecture, objective, and hyperparameters are the same as in the submitted
version. The
changes concern the data pipeline and the evaluation settings and are described in
`PASO_no_spline/REVISION_CHANGES.md`:

- MIT continuation records are merged, so partitions are disjoint by physical cell
  (140 records, 135 cells);
- SOH labels never remove a cycle from the input history;
- leave-one-protocol-out training is available, and joint and leave-one-family-out
  training can be restricted to chosen dataset families.

`result_paso_new/`, `PASO_new_paper/`, `COPY_MANIFEST.csv`, and
`VALIDATION_REPORT.json` belong to the **original submission** (commit `f4ffbd2`).
They were not produced by the revised code, and the source hashes in the manifest
refer to that commit. To reproduce those archived runs, check out `f4ffbd2`.
The outputs of the revision runs are not included here; they are available from the
corresponding author upon reasonable request.

## Contents

- `PASO_no_spline/`: model, training entry point, data loaders, extraction,
  objectives, metrics, runtime tools, tests, and original technical documentation.
- `result_paso_new/result_paso_new_mit/`: one domain, five variants.
- `result_paso_new/result_paso_new_tju/TJU_batch0` through `TJU_batch2`:
  three domains, five variants each.
- `result_paso_new/result_paso_new_xjtu/XJTU_batch0` through `XJTU_batch5`:
  six domains, five variants each.
- `PASO_new_paper/`: five existing empirical figure scripts and three ablation
  data CSVs. These scripts are companions to the paper; they do not constitute
  a complete automated build of every manuscript figure.
- `COPY_MANIFEST.csv`: SHA-256 hashes of original files and their copies.
- `VALIDATION_REPORT.json`: static and artifact validation results.

The 50 archived runs comprise `full`, `no_warp`, `no_local`, `fixed_gain`, and
`no_recovery` for each of ten domains. All use size M, training seed 42, and
battery split seed 42. The full model has 8,118 trainable parameters.
The main paper uses one-based domain names: TJU-1 corresponds to `TJU_batch0`,
and XJTU-1 corresponds to `XJTU_batch0` (likewise for subsequent batches).

No HUST data or experimental results are included. Two HUST loader/extraction
modules are retained because the original shared loader imports them at startup,
including for MIT/TJU/XJTU. This preserves the exact archived source fingerprint.
Original documentation and CLI options still mention HUST; these references do
not expand the scope of the released experiments.

## Installation and raw data

From this repository root, install the model dependencies with
`pip install -r PASO_no_spline/requirements.txt`.
The figure scripts additionally require `matplotlib`.
The original requirements are not version-pinned; recorded runtime versions for
each experiment are in that run's `config.json` under `hardware`.

Raw datasets are not bundled. Obtain the original MIT/TJU/XJTU data separately
and observe their distribution terms. Each run's config records its original
input location and format; these Kaggle paths are historical locations, not
portable local paths. XJTU runs used `raw_csv_full`, and MIT used raw JSON.
The archived `split.json` records cohort, battery identities, and provenance.
Do not replace the archived splits with a newly chosen split for comparisons.

## Training entry point (instructions only)

Use `PASO_no_spline/main_PASO.py` for the paper's single-domain experiments.
The unmodified `run_PASO_suite.py` also schedules HUST by default and should not
be used as a three-dataset paper runner without deliberately selecting commands.

For example, the MIT full-model command from the repository root is:

```text
python PASO_no_spline/main_PASO.py --experiment single --dataset MIT --batch 0 --size M --variant full --mit_root /path/to/MIT_json --split_mode battery --split_seed 42 --seed 42 --epochs 200 --batch_size 256 --seq_len 10 --seq_stride 3 --curve_len 100 --lr 0.001 --weight_decay 0.00001 --early_stop 25 --cache_hash_mode sha256 --cache_dir local_cache/mit --output_dir local_runs/mit
```

For TJU or XJTU, use the corresponding `--dataset`, `--batch`, and data-root
option, and consult that specific run's `config.json` for all settings rather
than assuming that every family uses identical hyperparameters. Save any new
outputs outside the archived `result_paso_new` tree.
No commands in this README were executed while assembling this release.

## Reading the archived results

Each run includes `model_best.pth`, `config.json`, `split.json`,
`normalizers.json`, `metrics.json`, endpoint-specific predictions and labels,
training history, bootstrap intervals, uncertainty calibration, and complexity
and runtime measurements.

`current_estimation` estimates the current cycle; `one_step_prior` predicts the
next cycle before its curve is available; `next_assimilation` estimates that
same next cycle after observing its curve. Compare `next_assimilation` with
`one_step_prior` when measuring the effect of next-cycle assimilation.
SOH errors are stored as fractions; multiply by 100 for the percentage values
reported in the paper. Family means are unweighted means over domain RMSEs.

There is no standalone checkpoint-only evaluation command provided by this
copy-only release. Prediction CSVs permit inspection of the saved outputs;
checkpoint archive validation does not establish that a new inference run will
reproduce those outputs. No checkpoint was unpickled or executed in packaging.

Some empirical figure scripts require raw TJU data at
`Dataset/TJU/Dataset_3_NCM_NCA_battery/` and write into
`PASO_new_paper/figs/`. That output directory is present for the copied CSVs.
Run scripts from the repository root to preserve their original relative paths.

This release does not assign a software license: the authors must choose and
authorize one before granting reuse rights. The original scientific-integrity
documentation is retained without alteration.
