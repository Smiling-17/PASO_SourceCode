# Revision changes

Based on commit `f4ffbd2` (submitted version).

**What did not change:** the PASO model (architecture, gate, objective, losses and
hyperparameters), the epoch and early-stopping protocol (200 epochs, patience 25), and the
seeds and split rules (except the MIT physical-cell merge below).

## 1. MIT: one sequence per physical cell

`utils/mit_curve_extraction.py`, function `merge_physical_cells`, called by `build_mit_cache`.

Five 2017-05-12 cells were stopped and later resumed as separate JSON records, and the
cycle index restarts at 0 in each continuation record. The two records of each cell share
one barcode.

Following Severson et al. (2019), each continuation record is appended to its first run:
- Records are grouped by barcode.
- Within a group, records are ordered by the first `summary.date_time_iso` timestamp. This
  is metadata only and never uses a label.
- Continuation cycles are renumbered to follow the first run, and the cycle-number context
  feature is updated to match.
- Delta channels are recomputed against the first run's reference curve.

The split audit (`dataloader/paso_dataloader.py`) now also checks
**physical-cell disjointness**, using the barcode when one is available. A run is not
eligible for primary claims if any physical cell appears in two partitions.

## 2. Label masking replaces label-based cycle removal

Files: `utils/data_integrity.py` (`classify_soh_label`), the three extractors, and
`dataloader/paso_dataloader.py` (`filter_label_valid_samples`).

**Before:** a cycle whose SOH label fell outside [0.5, 1.2] was removed before histories
were built. A label could therefore change which curves entered a sample's input history.

**Now:**
- Every cycle with an extractable input window is kept as an input observation.
- An invalid label is stored as NaN with `label_valid = False`.
- Such a label only removes that cycle as a training or scoring endpoint. A pair is
  scored only when both of its labels are valid.

Consequences:
- Input histories, gaps and masks are independent of every label. The test
  `test_changing_any_label_never_changes_model_inputs` checks this directly.
- A discharge-capacity value that is missing or not positive no longer removes a cycle
  from the inputs.

Delta channels are zeroed before each battery's actual reference cycle (`reference_cycle`),
instead of before the literal cycle 10.

## 3. Resume and time budget (run infrastructure)

File: `main_PASO.py`.

`checkpoint_last.pth` is written after every epoch. It holds the model, optimizer,
scheduler, AMP scaler, Python/NumPy/Torch RNG states, the sampler generator states, the
training history and the early-stopping state.

New options:
- `--resume` continues a run directory in place.
- `--resume_from DIR` copies a suspended run (for example an earlier Kaggle session's
  output) and continues it.
- `--max_train_minutes` suspends the run cleanly before the budget runs out, with
  `run_status = "suspended"`.

These options are excluded from the run signature. The checkpoint restores model,
optimizer, scheduler, AMP scaler, all RNG states and the sampler/loader generators.
Check on TJU batch 2, 4 epochs, GPU without AMP: a run suspended after epoch 2 and
resumed gave per-epoch losses within 3e-8 and test predictions within 1.1e-6 of the
uninterrupted run. The same size of difference already appears at epoch 2, before
any resume, so it comes from GPU floating-point nondeterminism.

`kaggle/run_queue.py` runs a list of jobs within one session. It carries completed jobs
over and resumes suspended ones.

## 4. Unseen-protocol and family-restricted transfer

- `--experiment lopo --dataset XJTU --holdout_batch k`: trains on the other XJTU protocol
  batches, selects the model and fits calibration on their validation cells, and tests on
  every label-valid pair of the held-out batch.
- `--families MIT,TJU,XJTU` restricts `joint` and `lodo` runs to the dataset families used
  in the paper.

## Cache versions

The extractor version is now 3. Cache file names carry `v3`, so caches from the submitted
version are never reused by mistake.
