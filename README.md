# Monthly diffusion: Derecho campaign

This branch preserves the numerical model in `release/vae-enso-v1` at
`c73f3b7424ed368c625cf91fe47f67b3ad124ee6`. The reference is the β=0.01 VAE pair
`ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01` and its
`transition_factorized_2blocks` model. `provenance/baseline.json` records the
selected checkpoints, preprocessing, training choices and external artifact hashes.
The release branch remains available; this cleanup introduces no new architecture.

There are four experiment drivers. Training loops are in the drivers, numerical
operations are in `monthly_diffusion`, and file/metric helpers are in
`scripts/_support`. Only `monthly_diffusion*` is installed. No training data,
weights or generated trajectories are committed.

The 40-fit Derecho PBS campaign is in `campaign/`. Edit `campaign/site.toml`,
then run these from the checkout on Derecho:

```bash
python campaign/manage.py dry-run
python campaign/manage.py submit
python campaign/manage.py status
python campaign/manage.py retry
```

Submission freezes the source and manifest, requests ten four-GPU array elements,
and runs four independent single-GPU cases per node. Retry packs only unfinished
cases into a new submission. See [campaign/README.md](campaign/README.md) for the
exact site setup, PBS status/cancellation commands, artifact layout and restart
checks. The scientific entry points below remain the same four drivers.

## Install and inputs

From this checkout, create the shared training/evaluation environment:

```bash
conda env create -f environment.yml
conda activate monthly-diffusion-campaign
python -m pip install --no-deps -e .
python -m pip check
```

On Derecho, first run `module load conda`. Load `conda cuda` and activate this
same environment in each GPU job. The separate environment name leaves an
existing `monthly-diffusion` environment untouched.

`environment.yml` supports native Apple Silicon macOS and Linux x86_64/Derecho.
It pins Python 3.12 and PyTorch 2.14.1, matching the tested PyTorch release.
Pip platform markers select the Mac wheel or the Linux CUDA 12.6 wheel, including
its CUDA runtime libraries. No separate `cudatoolkit` or compiler installation is
needed for these models. The NVIDIA driver is supplied by Derecho; CUDA execution
requires an allocated GPU, not a login node. Apple Silicon uses `--device mps`.
See the [official wheel instructions](https://pytorch.org/get-started/previous-versions/).

The environment includes xarray, SciPy, NetCDF/HDF5, Zarr v2, Dask, Matplotlib,
Cartopy, cmocean, statistical diagnostics and JupyterLab. Conda supplies the
compiled scientific/geospatial libraries; pip supplies PyTorch. `--no-deps`
above installs the checkout without replacing Conda's libraries. The YAML is a
portable specification, not an exact cross-platform lockfile. Record the resolved
environment alongside each campaign:

```bash
conda env export --no-builds > environment-resolved.yml
python -m pip freeze > requirements-resolved.txt
```

Check the accelerator from the machine/job where training will run:

```bash
python -c 'import torch; print("torch:", torch.__version__, "CUDA runtime:", torch.version.cuda, "CUDA available:", torch.cuda.is_available(), "MPS available:", torch.backends.mps.is_available())'
```

Cartopy downloads coastline data on first use. Before plotting on a compute node
without internet access, cache the global-map coastlines on the login node using
the same account/environment:

```bash
python -c 'from cartopy.io.shapereader import natural_earth; print(natural_earth(resolution="110m", category="physical", name="coastline"))'
```

If managing your own environment, the package requires Python 3.11 or newer;
install a compatible PyTorch build and then `python -m pip install -e '.[test]'`.

On Derecho, run training inside an allocated GPU job and use `--device cuda`.
Each case uses its own `--run` directory, so jobs can share this checkout without
editing Python files. Each model trains on one GPU; `campaign/` handles PBS
submission and case packing without changing the scientific training loops.
Derecho's [main queue](https://ncar-hpc-docs.readthedocs.io/en/latest/pbs/charging/)
currently has a 12-hour limit. The commands below use an 11-hour process limit,
leaving time to exit cleanly. Run the AE training, diffusion training and rollout
in separate GPU jobs when using the four commands directly. The campaign runner
instead passes each command the remaining time in its current allocation.

Required inputs are one **canonical monthly member** NetCDF or consolidated Zarr
file and a monthly CO₂ NetCDF file with `co2(time)` in ppm. Fields must use the
checkpoint's native grid, units and names. The reader accepts `ohc300_700` as an
alias for `ohc700_minus_ohc300`. It does not regrid or convert physical units.
The member file must contain static `phi_s(lat,lon)` and `lsm(lat,lon)` and cover
the complete requested training/validation intervals. Time must be contiguous
and unique. Extra variables in the source file are ignored.

The model variable order is:

- Atmosphere: `sfcWind`, `t2m`, `tcwv`, `mtpr`, `mslp`, `olr`, `z500`,
  `tau300_700`, `t850`, `t500`, `u200`, `v200`, `u50`, `ssrd`, `tau_x`, `tau_y`.
- Ocean: `sst`, `ssh`, `sss`, `mld`, `sic`, `d20`, `ohc300`,
  `ohc700_minus_ohc300`. There is no SIVOL input and no special ice loss weight.

`monthly_diffusion/preprocessing.py` contains the ordered variable definitions
and units. Positive fields use inverse softplus with the original scales:
wind 5 m/s; water vapor 10 kg/m²; precipitation 1e-5 kg/m²/s; surface solar
radiation 100 W/m²; mixed-layer depth 5 m; D20 50 m. SIC uses logit with clipping
to [1e-4, 1−1e-4]. Other fields use identity. The inverse-softplus input floor is
1e-6 in scaled units. Constant finite cells remain valid; missing cells retain
per-variable masks. Annual zonal means and one **unweighted** residual standard
deviation per variable are fitted using training months only. The reconstruction
loss separately uses normalized cosine-latitude weights over valid cells.

## Four commands

Replace the example input paths. Both training drivers default to seed 20260716,
1,000 epochs, batch size 4, patience 5, AdamW LR 1e-3, weight decay 1e-4,
epsilon 1e-6, and EMA decay 0.995. Their maximum runtime defaults to four hours;
`--walltime-hours` changes runtime, not the epoch budget or completion criterion.

1. Train atmosphere and ocean β-VAEs, then cache their selected posterior means:

```bash
python -u scripts/train_autoencoders.py \
  --data /data/e3sm_member.nc --co2 /data/co2_monthly.nc \
  --run runs/member01_seed01 \
  --train 1966-01 2006-12 --validation 1958-01 1965-12 \
  --seed 20260716 --device cuda --walltime-hours 11
```

By default, each component's normalized inputs and masked raw physical targets
are precomputed once into CPU tensors, using exactly the same monthly transforms
as the on-demand reader. Raw fields are then released. At 1°, the 492 training
plus 96 validation months occupy about 4.54 GiB for atmosphere or 2.27 GiB for
ocean; only one component is prepared at a time. Preparation is checked against
the walltime budget and logged separately from epoch timing. Batch size, sample
order, posterior draws and optimizer updates are unchanged. Add `--stream` to
read and preprocess each physical sample lazily instead, when memory is limited.
The CPU input tensors are rebuilt on restart, not written to the run directory.
See `benchmarks/README.md` for measured timings and a reproducible benchmark.

The fitted scaler always uses
selected training posterior **means**, pooled over months and nodes: four means
and four standard deviations per component. VAE training itself samples the
posterior and minimizes equal-variable area MSE + 0.01 × mean KL per latent
coordinate. Validation selects the best EMA using a fixed posterior-draw seed.

2. Refit noise memory for this AE pair:

```bash
python -u scripts/calibrate_noise.py --run runs/member01_seed01
```

This fits pooled lag-one correlation after removing each latent coordinate's
calendar-month mean and a linear time trend, then uses τ = −1/log(ρ₁), in months.
The detrending is **only for calibration**: cached diffusion targets are unchanged.
Calibration refuses unsupported correlations instead of silently substituting a
noise timescale. It records hashes of both weights, preprocessing and caches.

3. Train the coupled transition using only cached means and CO₂:

```bash
python -u scripts/train_diffusion.py \
  --ae-run runs/member01_seed01 \
  --run runs/member01_seed01/transition_factorized_2blocks \
  --seed 20260716 --device cuda --walltime-hours 11
```

The driver reads the AE files for provenance checks, but never constructs an AE
or opens physical training fields. `--co2 /new/location/co2_monthly.nc` permits a
relocated forcing file; its aligned values must match the AE training forcing.

The objective uses two observed history months and three equally weighted forecast
months. Generated histories remain attached across forecast steps. Each head sees
detached cross-component context. Each component starts a fresh calibrated AR(1)
chain per window; the **same draw** corrupts that month's target and seeds the
sampler generating the next history. Diffusion levels are freshly drawn per sample
from the 1,000-level schedule. Backpropagation uses 0.01 × loss; selection and
reported validation MSE are unscaled. Seven denoising evaluations generate
training histories. Validation averages two fixed random seeds.

4. Generate a latent-only autonomous ensemble:

```bash
python -u scripts/generate_rollout.py \
  --run runs/member01_seed01/transition_factorized_2blocks \
  --data /data/initialization_member.nc --co2 /data/co2_monthly.nc \
  --output runs/member01_seed01/rollouts/ssp370_seed41 \
  --start 1966-01 --months 1620 --members 3 --seed 41 \
  --device cuda --walltime-hours 11
```

`--start` is the **first predicted month**. The member file must supply the two
preceding observations. They are encoded using their observed CO₂. Add
`--constant-co2 348.040157969405` for stationary forcing after initialization;
this does not retroactively change how the initial observations are encoded.
The forcing trajectory must cover every requested month; no extrapolation is
inferred. Ensemble IDs are zero-based integers. Changing initialization member,
forcing, seed, member count, model, or sampler requires a new output directory.

Evaluation always uses the 31 timesteps from `refined_timesteps(5)`, retaining all
seven training evaluations. Both training and inference use the same paired
DPM-Solver++ 2M midpoint implementation, v-prediction and Jacobi coupling.

## Completion, interruption and restart

Rerun the **same command** after interruption. No special resume flag is needed.
`latest.pt` is an atomic completed-epoch transaction containing online weights,
optimizer, EMA, RNG, counters, history and the best EMA snapshot. An interrupted
partial epoch is replayed from that transaction. An epoch-zero transaction covers
interruption before the first validation. SIGTERM, SIGINT and SIGUSR1 request
interruption at the next check. Exit status 75 means interrupted, not completed.
A hard kill also leaves the last atomic checkpoint usable.

Only early stopping or the epoch budget publishes `model.pt`. Walltime expiry
does not select a best model or advance to another training stage. Thus sequential
scheduler jobs should require the previous command to exit successfully. A
selected stage is retained when the command is repeated; use a new run directory
to start a new fit. `--epochs` can extend an **interrupted**, unfinished run.

Rollouts commit 12-month chunks (and a final shorter chunk). A restart retains
both history months, their dates, the last terminal noise for each component,
CPU/device RNG state, and the step counter. It does **not** re-encode decoded
fields. On interruption within a chunk, at most that unfinished chunk is replayed.
There is no full monthly noise archive. Same-device interrupted/uninterrupted
rollouts are tested for exact equality; bitwise identity across devices or
PyTorch versions is not promised.

## Retain these artifacts

| Purpose | Files |
| --- | --- |
| Decode latents | `atmosphere/{model,setup,normalizer}.pt`, `ocean/{model,setup,normalizer}.pt`, `run.json`, and latent chunks |
| Continue rollout | Above, `diffusion/{model,setup}.pt`, rollout `identity.json`, `initial_state.pt`, all committed `chunk-*.pt`, initialization source and forcing files |
| Resume unfinished training | Above where available, component `latest.pt`, `setup.pt`, `training_options.pt`, `objective.json`, `initial_weights.pt`, original inputs; diffusion also needs the two `latents.pt` caches and `calibration.json` |
| Audit/retrain | Keep `provenance/baseline.json`, run/AE-source records, calibration, initial weights, history CSVs/logs, selected checkpoints and training caches |

`setup.pt` retains fitted physical transforms, masks, centers/scales, statics,
geometry parameters and split provenance. `normalizer.pt` contains channel
moments, dates and hashes tying them to the selected AE and original latent cache.
`latents.pt` is needed for calibration/retraining, **not inference or decoding**.
The transition directory uses relative links to AE artifacts: preserve their
source directories or copy the link targets when transferring a run.

Each latent chunk stores atmosphere/ocean arrays, dates, member IDs, actual
forcing values, model/scaler identities and boundary restart state. Decode only
the chunks you need, using the installed package:

```python
from monthly_diffusion import decode_chunk

fields = decode_chunk(
    "runs/member01_seed01/transition_factorized_2blocks",
    "runs/member01_seed01/rollouts/ssp370_seed41/chunk-00010.pt",
    device="cuda",
)
fields.to_netcdf("selected_months.nc")
```

For array-level work, `load_models(run)` returns `model.encode(atmos, ocean, co2=...)`,
`model.transition.sample(...)`, `model.decode(a, o, co2=...)`, and
`model.rollout(..., state=...)`. `Forecast.state_dict()` supplies restart state;
`monthly_diffusion.checkpoints.atomic_save` writes it. `load_autoencoder` and
`load_diffusion` also load individual selected models. Legacy parameter-name and
preprocessing-object paths are translated when loading the winning checkpoints.
Old releases that stored scalers only inside caches can be upgraded explicitly
with `monthly_diffusion.loading.export_normalizers(run)` before removing caches.

## What changed and how it was checked

- Kept the M4/M3/M2 width-32, four-channel shared-FiLM β-VAE, 6/6/4 refiners,
  raw fixed-transfer bypasses, variational heads and ocean support masks.
- Kept the factorized two-block width-152/eight-head DiT (2,068,152 total
  parameters), calendar conditioning and target-month log(CO₂/280).
- Moved active reconstruction/KL/rollout losses into `losses.py`, calibration and
  regression math into `calibration.py`, and the paired sampler plus timestep
  refinement into `sampler.py`. Retained geometry/ECC dependencies, including
  `_ecc_reference.py`.
- Removed `workflows/`, plotting/reconstruction/analysis drivers, alternate
  denoisers/coupling modes, weather support, guidance/background/prognostic and
  dynamics experiments. Removed full-period physical reconstruction from the
  default pipeline. Old code remains on the release branch.
- Extracted identity guards and initial-weight records before deleting their old
  analysis modules. Training bookkeeping is outside the installed package.

Run `python -m pytest -q`. `tests/parity_probe.py` runs the same numerical probe
in separate interpreters against the pinned release and this branch. To repeat
production-weight parity, provide `PARITY_REFERENCE` (a checkout at the commit
above) and `WINNER_RUN` (the original AE run directory) to pytest. External
checkpoint hashes are checked against `provenance/baseline.json` first.

The cleanup was verified on CPU with both reproducible small fixtures and the
actual winning weights. Preprocessing fits, posterior means, decoded fields and
masks, calibration τ, three-step losses and gradients, and 31-evaluation samples
matched bit for bit. Tests also cover calibration identity rejection, physical
units, masked area losses, shared corruption/sampling noise, attached histories,
training/rollout interruption and decoding with both training caches removed.
CUDA/Derecho numerical parity still needs a check on that hardware. See
`provenance/cleanup_verification.json` for the local verification record.
The other provenance records describe the pinned release and are retained unchanged.
