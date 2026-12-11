# Derecho sensitivity campaign

Run these commands from the `cleanup/derecho-campaign` checkout. The numerical
reference remains `release/vae-enso-v1` at
`c73f3b7424ed368c625cf91fe47f67b3ad124ee6`. `provenance/baseline.json` and the four
release-matched drivers define the model; the campaign does not substitute a new
trainer, denoiser or objective.

## Configure once

Use the existing `environment.yml` environment:

```bash
module load conda cuda
conda activate monthly-diffusion-campaign
python -m pip install --no-deps -e .
```

Edit **`campaign/site.toml`**. Set your actual PBS project account. Check the
member paths, CO₂ path and persistent output root. The supplied r1 path and CO₂
path are the `/glade/work/khall/MDv1/` paths already used for training. The member
template substitutes r1 through r21, but **r6–r21 must also exist**. Use the
`[member_files]` overrides if they live elsewhere; a directory named
`e3smv2-five-member-1850-2100` does not establish their presence. Submission
checks every file before asking PBS for resources.

The same file controls environment activation, Python, walltime, CPU threads per
case and the maximum simultaneous nodes. Defaults are 12 hours, four threads per
case and two concurrent nodes. `max_concurrent_nodes = 10` allows all ten nodes
to run at once, subject to scheduling. Resource requests are one exclusive node,
64 CPUs, four GPUs and 400 GB RAM per array element, on `main`. These follow the
[NCAR PBS resource syntax](https://ncar-hpc-docs.readthedocs.io/en/latest/pbs/job-scripts/)
and [Derecho main queue limits](https://ncar-hpc-docs.readthedocs.io/en/latest/pbs/charging/).

Each node verifies the source snapshot, Python executable, package location,
PyTorch/CUDA imports and four visible GPUs. Each case then verifies a CUDA
operation with exactly one visible GPU. Separate `CUDA_VISIBLE_DEVICES` values
bind the four processes; CPU affinity and OMP/MKL/OpenBLAS/NumExpr thread limits
bound their CPU use. CUDA execution must occur in the allocation; the planning
commands themselves can run on a login node.

## Submit, inspect, retry

Print all 40 unique cases and all ten array-index mappings; no files are written
and no cluster data/GPU is needed:

```bash
python campaign/manage.py dry-run
```

Submit the fresh array:

```bash
python campaign/manage.py submit
```

The command prints the exact `qsub` invocation and resulting PBS job ID. It uses
`-J 0-9%2` with the default concurrency cap, requests `main`, and saves its job ID
and command in the submission directory. To inspect the frozen source, mapping
and Bash script without submitting:

```bash
python campaign/manage.py submit --prepare-only
```

That command prints the exact `qsub` command for the prepared submission. Execute
that printed command to submit that specific snapshot, or rerun `submit` to
prepare and submit a new one. `--site /absolute/path/site.toml` and
`--manifest /absolute/path/manifest.csv` work on every planning command.

Inspect artifact-verified completion and the last recorded stage/exit status:

```bash
python campaign/manage.py status
```

Check PBS itself using the ID printed by `submit` (quote array IDs in shells
such as zsh):

```bash
qstat -t 'JOB_ID[].desched1'
```

Replace the entire quoted argument with your actual ID. `status` also prints a
ready-to-copy command for the latest submitted array. A recorded `running` stage
can be stale after a hard node failure; `qstat` is authoritative about whether
the allocation still exists.

After the previous array has ended, retry **only incomplete cases**:

```bash
python campaign/manage.py retry
```

If you must stop the current array first:

```bash
qdel 'JOB_ID[].desched1'
python campaign/manage.py retry
```

Wait until PBS has removed the old running elements before retrying. Case locks
also prevent overlapping writers if submissions accidentally overlap. A retry
freezes a new incomplete-case list and groups it into fours. Five remaining
cases become groups of four and one. One to four remaining cases use a single
ordinary PBS job, because PBS rejects a single-element array. Completed stages
and successful sibling cases are retained. No automatic resubmission loop is
installed; repeat `retry` after each allocation until `status` reports 40/40.

Changing resource limits or activation commands is allowed between submissions.
Changing code, the case manifest, input identities or evaluation seed mapping
requires a **new output root**. This prevents mixing scientific configurations.
Every submission copies the executable Python source, baseline and environment
specification into `submissions/.../code/`; jobs do not execute a mutable live
checkout. The recorded Git revision plus file hashes identify local edits too.

## Cases and evaluation

`manifest.csv` is the single case table. IDs contain era, training member and
training seed. Its checked Cartesian product is:

| Era | Validation | Training | Within-member test |
| --- | --- | --- | --- |
| Early historical | 1850–1857 | 1858–1898 | 1899–1906 |
| Early 20th century | 1900–1907 | 1908–1948 | 1949–1956 |
| Reanalysis-matched | 1958–1965 | 1966–2006 | 2007–2014 |
| Late SSP3-7.0 | 2042–2049 | 2050–2090 | 2091–2098 |

Years include January through December. Each era has five training members,
r1i1p1f1–r5i1p1f1, and two end-to-end seeds. All fits have 492 training and 96
validation months. The test intervals are recorded and reserved for evaluation;
they do not fit preprocessing, choose checkpoints, or enter noise calibration.
The batch path does not compute full-field test scores or plots.

To edit the two training seeds, regenerate the manifest **before submission**:

```bash
python campaign/manage.py write-manifest --seeds 20260716 20260717
```

The two rollout **base** seeds live separately in `site.toml`. A stable SHA-256
mapping of `(base seed, held-out member ID)` supplies 32 distinct noise seeds per
start year. This gives two independent noise realizations for each r6–r21 initial
state, while pairing noise across all fits and both initialization years. It
avoids sharing just two noise realizations across all 16 members. The actual
derived seeds, member IDs and trajectory paths are saved in each case's
`evaluation.json` and in the immutable campaign protocol.

For every fit:

- Initialize with observed January and February 1850 of each r6–r21 member;
  predict March 1850 through December 2100 (3,010 months).
- Independently initialize with January and February 2050 of those same members;
  predict March 2050 through December 2100 (610 months).
- Use the supplied historical/SSP3-7.0 CO₂ file for observed initialization and
  subsequent forcing. There are 32 trajectories per start, 64 per fit, and
  2,560 trajectories across the campaign.

The archive's `member=0` is the single noise realization in that particular
archive. The E3SM initialization member and the actual noise seed are identified
by `evaluation.json`, the archive path, its source record and its verification
receipt. These distinguish all 32 trajectories even though each archive stores
one trajectory.

## What each case runs

1. `scripts/train_autoencoders.py`: both β=0.01 VAEs, fitted train-only physical
   preprocessing and per-channel latent scalers, normalized train/validation
   posterior **mean** caches. The AE reconstruction training itself samples the
   posterior, as in the release. Physical inputs/targets are prepared once into
   CPU tensors per component, avoiding repeated xarray transforms each epoch.
   Atmosphere inputs use 4.54 GiB per case at 1° (18.2 GiB for four concurrent
   atmosphere caches); ocean inputs use 2.27 GiB. Preparing a component briefly
   also retains its loaded raw fields. This is separate from the small latent
   caches used by diffusion. See `benchmarks/README.md` for parity and timings.
2. `scripts/calibrate_noise.py`: independently fit atmosphere and ocean lag-one
   correlations after removing month means and linear trend **for calibration
   only**; use τ = −1/log(ρ₁). Retain the model/setup/cache identity checks.
3. `scripts/train_diffusion.py`: coupled two-block width-152 DiT, eight heads,
   factorized calendar/target-month log-CO₂ FiLM, equal three-step objective,
   attached generated own histories, detached cross-component context, calibrated
   component AR(1) chains shared by corruption and sampling. AdamW, EMA, selection,
   0.01 backprop multiplier, seven training evaluations and all other scientific
   settings remain in the release-matched driver.
4. `scripts/generate_rollout.py`: 31 evaluation timesteps, autonomous coupled
   latents, twelve-month chunks, last partial chunk, and exact restart state.
   It never generates a full-period physical-field archive in this pipeline.

The campaign verifies that selected weights are the committed best validation
EMA, that training actually reached early stopping or its 1,000-epoch budget,
and that all architecture/preprocessing/training settings match the baseline
apart from case-specific fitted values and seeds. Calibration is recomputed and
compared. Every rollout chunk is checked for chronology, dimensions, finite
latents, matching forcing/model identities, two exact history months, terminal
noise and RNG. The final chunk of **each trajectory** is decoded and checked for
physical variable order, units, dates, dimensions and train-fitted valid masks.
These decoded fields are discarded after verification.

## Walltime and artifacts to retain

The node stops cases ten minutes before its configured walltime and gives them
two minutes to exit. Every training/rollout command receives the remaining node
budget explicitly; the old four-hour default is never inherited. Training
interruptions exit 75, and do not publish a partially fitted model. Each complete
epoch commits optimizer, EMA, RNG, best snapshot and progress together. An
interrupted partial epoch is replayed. Rollouts resume from the last committed
twelve-month chunk, with both history months and component terminal noises;
they never initialize by re-encoding decoded output. A hard kill can lose only
uncommitted work. Neither a walltime exit nor the presence of `model.pt` alone
creates a case-complete marker.

One allocation need not finish an entire case: fitting plus 64 long rollouts may
span several allocations. The retry command is the normal continuation path.

```text
OUTPUT_ROOT/
  protocol.json                         # frozen science, inputs, evaluation map
  submissions/<submission>/
    manifest.csv, plan.json, array.pbs, job.json
    code/                               # actual executed source snapshot
    nodes/<attempt>/                    # node environment, per-case outer logs/exits
  cases/<case_id>/
    identity.json, evaluation.json, status.json
    attempts/, logs/<attempt>/          # commands, timings, GPU/CPU provenance
    ae/
      run.json, calibration.json
      atmosphere/, ocean/               # setup, selected/latest/best weights,
                                        # initial weights, scalers, latent caches
      transition_factorized_2blocks/
        ae_source.json, run.json
        atmosphere/, ocean/             # relative links to decoding artifacts
        diffusion/                      # model, optimizer/EMA/RNG progress, settings
    rollouts/from_1850/<member>/noise_<base_seed>/
      identity.json, initial_state.pt, chunk-*.pt, verified.json
    rollouts/from_2050/<member>/noise_<base_seed>/...
    verified/                           # content-hashed stage verification receipts
    complete.json                       # only after every required check passes
```

Keep the entire case tree during the campaign, including training caches and
latest checkpoints. For later decode, keep selected AE weights, fitted setups
(preprocessing/statics), `normalizer.pt` sidecars, run records, the matching
transition identity and latent chunks (which contain their forcing). Full
training caches are not needed by `decode_chunk`. Preserve relative links when
copying a case, or retain the linked targets. Restart also needs the last chunk's
history/noise/RNG state, the same executable code and compatible device/software.

Example on-demand decode, outside the batch path:

```python
from monthly_diffusion.loading import decode_chunk
fields = decode_chunk(
    "/absolute/case/ae/transition_factorized_2blocks",
    "/absolute/case/rollouts/from_2050/r6i1p1f1/noise_20261123/chunk-00050.pt",
    device="cuda",
)
```

Stage receipts store SHA-256 hashes. Fast status/retry checks use file sizes and
modification times to detect subsequent edits without rereading all tensors on
the login node. A missing/changed artifact invalidates completion; corrupt
selected artifacts cause an explicit failure rather than silent retraining.

## Local verification

```bash
python -m pytest -q tests/test_campaign.py tests/test_training_restart.py tests/test_release_rollout.py
python -m pytest -q
```

Campaign tests cover manifest coverage and seed separation, partial-node retry
packing, immutable submission lists, writer locks, resource/command generation,
Bash syntax, distinct GPU/CPU assignments with an emulated allocation, sibling
failure isolation, walltime signal forwarding, and real small-model training/calibration/rollout/decode
checks. Existing tests check interrupted training and rollout equivalence and
decode without training caches. The release parity tests compare model math
against the pinned source, using external winning weights when available.
PBS scheduling and actual CUDA execution require validation on Derecho; the
local emulated allocation does not establish GPU numerical parity.

Validation on the development Mac: **45 passed, 2 MPS tests skipped**. Both pinned
release parity tests passed, including the comparison with the original winning
weights (preprocessing, posterior means, decode/masks, calibrated memory, losses,
gradients and sampled latents). No PBS job or CUDA numerical comparison was run
from this off-cluster session.
