# Monthly diffusion: VAE–ENSO baseline

This branch preserves the coupled model selected in December 2026: two spherical
beta-VAEs and a two-block factorized-FiLM latent DiT. It includes the actual model
implementation, editable training loops, autonomous rollout, and the diagnostics
used to evaluate the model. Older experiment entry points are excluded.

The strongest result is the long stationary-CO2 control: ENSO-like variability,
a negative annual-lag ACF and recharge/teleconnection structure persist over
135 years. High-forcing extrapolation remains a limitation: the rising-CO2 run
loses ENSO variance. This release freezes that result; it does not claim to fix it.

## Install

Use Python 3.11 or newer on Linux or macOS. Install the appropriate PyTorch build
for your GPU first, then from this checkout:

```bash
python -m pip install -e '.[workflows,plots,test]'
python -m pytest -q
```

The scripts use CUDA, MPS or CPU, and expose `DEVICE` near the top. Cartopy may
download Natural Earth coastlines on its first plotting call. Tested package
versions are recorded in `provenance/tested_environment.json`; exact training
trajectories are not guaranteed across hardware/PyTorch versions.

## Run the baseline from data

Open `scripts/train_autoencoders.py` and edit `DATA_ROOT`, `DATA`, `CO2`, and
`RUN_DIR`. It trains atmosphere and then ocean, fits preprocessing on training
months only, exports both selected models, and caches their posterior-mean
latents. No older experiment, checkpoint or separately installed legacy model
is required. Architecture and optimizer choices are ordinary assignments in
that script, followed by the training loops.

Input is a canonical monthly NetCDF or Zarr dataset from monthly-diffusion-data:
`time`, `lat`, `lon`, physical variables in the documented source units, and
`phi_s`/`lsm` statics. The CO2 file supplies monthly ppm. The default dataset is
E3SMv2 member r1i1p1f1, 1850–2100. Missing values define variable support;
constant valid sea-ice cells remain training targets.

The default output is `runs/vae_enso`. If you change that directory, change the
top-level `RUN`, `AE_RUN` or `SOURCE_RUN` assignment in the downstream scripts
you use. Data and training periods are then read from its saved `run.json`.
For ensemble-based diagnostics, also set `REFERENCE_PATHS` in
`scripts/beta_vae/analyze_ae_enso.py` to the available E3SM members (at least two).
The supplied comparison uses five reference members and three generated members.

Run everything sequentially, including both prescribed and stationary forcing:

```bash
bash scripts/run_pipeline.sh
```

Or run the main stages separately:

```bash
python -u scripts/train_autoencoders.py
python -u scripts/beta_vae/calibrate_noise.py
python -u scripts/beta_vae/train_diffusion.py
bash scripts/run_analysis.sh
```

Each training component has a four-hour budget, 1000-epoch maximum and patience
five. The best EMA checkpoint is selected at completion or the time limit.
Interrupted training restores optimizer, EMA and random state from `latest.pt`.
Once `model.pt` is selected, rerunning the script keeps it and checks/finishes its
exports rather than starting a new experiment. Use a new directory to retrain.

Full-period AE reconstruction produces physical annual Zarr shards and can take
substantial disk space. Outputs live under the run directory; you can place that
directory on another volume. Rollouts save much smaller latent archives and
decode one year at a time for the comparison. They resume from exact latent
history, persistent noise and RNG state, never by re-encoding decoded fields.

## Other initial states, ensemble sizes and forcings

`scripts/generate_rollout.py` is a standalone entry point for sensitivity runs.
It requires only selected AE/DiT weights, latent scalers and the input data, not
a full AE reconstruction archive. Edit:

| Assignment | Meaning |
| --- | --- |
| `RUN` | Directory containing `diffusion/`, `atmosphere/`, `ocean/`, `run.json` |
| `OUTPUT` | New directory for this initialization/forcing/seed combination |
| `INITIAL_DATA` | Another canonical member file, or `None` for the training member |
| `FIRST_MONTH` | First predicted month; the preceding two months are observed history |
| `MONTHS`, `MEMBERS`, `SEED` | Forecast length, independent ensemble size and noise seed |
| `FORCING_FILE` | Alternative monthly ppm file, or `None` for the original |
| `CONSTANT_CO2_PPM` | Fixed rollout forcing, or `None` for prescribed forcing |
| `DECODE` | Also write native-grid physical NetCDF chunks |

```bash
python -u scripts/generate_rollout.py
```

Initialization always uses observed CO2 when encoding the two history months.
Constant forcing is applied only afterwards. Different initial states with the
same seed share the noise sequence; different seeds provide independent draws.
Identity checks reject resuming an archive with changed settings or models.
This general script supports any start month and partial final years. The
`beta_vae` comparative-analysis scripts intentionally retain the original
1966–2100 windows and archive layout; they are not automatically retargeted to
arbitrary sensitivity archives. Set `DECODE=True` to export physical fields for
those cases and use the reusable functions in `workflows/analysis/`.

For new training members or periods, copy/edit the training script, select a new
run directory, and refit both preprocessing and noise calibration. Do not reuse
another member's fitted normalization by accident.

## What is frozen

| Component | Selected implementation |
| --- | --- |
| Autoencoders | M4/M3/M2, width 32, four latent channels, 6/6/4 ECC refiners per side |
| AE transfers | Raw mean-pooling/interpolation bypass plus conditioned learned transfer |
| AE conditioning | Shared encoder/decoder factorized FiLM; statics, month, `log(CO2/280)`; residual paths only |
| AE conditioning MLPs | Month width 64/depth 7; CO2 width 64/depth 2 |
| VAE objective | Equal-variable latitude-weighted reconstruction MSE + 0.01 × mean KL per latent coordinate |
| Physical preprocessing | Canonical inverse-softplus/logit transforms; annual zonal centering; **unweighted shared** std per variable |
| Ocean variables | SST, SSH, SSS, MLD, SIC, D20, OHC300, OHC300–700; no SIVOL |
| Latents for DiT | Deterministic posterior means; training-fitted mean/std per channel |
| DiT | Coupled factorized frozen-style attention, 2 blocks, width 152, 8 heads, calendar width 304; 2,068,152 parameters total |
| DiT conditioning | Current/previous/target month, diffusion noise level, target `log(CO2/280)`; whole-state factorized FiLM |
| Transition objective | Three forecast steps, two history months; attached histories; Jacobi coupling, no cross-component gradients |
| Diffusion noise | Fresh calibrated AR(1) chain, consistently shared between target corruption and sampled rollout history |
| Sampling | 7 denoising evaluations during training; 31 for evaluation |
| Optimizer | AdamW, LR 0.001, weight decay 0.0001, epsilon 0.000001, batch 4; EMA 0.995 |
| Periods | Train 1966–2006; validation 1958–1965 |

The legacy `gridpoint_scaling="local"` option in **annual-zonal** mode means the
historical unweighted shared scalar scale. It does not mean per-gridpoint scaling
in this configuration. The reconstruction loss still uses valid-cell cosine
latitude weights, normalized separately for every variable.

Noise timescales are calibrated from training latents after removing monthly
means and a linear trend **for that diagnostic only**. Diffusion trains on the
original normalized latent values. The selected fit was approximately 0.5224
months for atmosphere and 3.0289 months for ocean; fresh AEs get fresh fits.

## Code and artifacts

- `monthly_diffusion/`: geometry, ECCs, encoder/decoder, FiLM, denoiser, preprocessing,
  checkpoint loading and monthly forecast iterator. These modules were copied
  unchanged from the selected implementation, including shared optional classes
  needed for existing checkpoint compatibility.
- `scripts/train_autoencoders.py`: both explicit VAE training loops.
- `scripts/beta_vae/train_diffusion.py`: explicit coupled diffusion training loop.
- `scripts/beta_vae/`: PCA, calibration, AE trajectories, paired forced/control
  rollouts, global means, forced maps, ENSO, PDO/NAO/QBO and recharge diagnostics.
- `workflows/`: data readers, checkpoint/training bookkeeping and analysis helpers.
- `provenance/`: source hashes, selected model identities, environment and parity
  checks. Checkpoints, datasets and generated plots are **not** in Git.

For the active architecture, start at `FiLM`, `RefinementBlock`, `Encoder` and
`Decoder` in `monthly_diffusion/autoencoder.py`, and `CalendarFiLM`,
`FrozenDiTBlock`, `FrozenDiT`, `LatentDiffusion` and `CoupledLatentDiffusion` in
`monthly_diffusion/diffusion.py`. The training loss is `rollout_loss` in
`workflows/training/losses.py`; the autonomous loop is `Forecast` in
`monthly_diffusion/rollout.py`.

The winning external artifact is
`ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01`, with selected AE epochs
308/276 and DiT epoch 70 in `transition_factorized_2blocks`. The similarly named
posterior-sampling transition is not this baseline. `provenance/baseline.json`
records hashes of the exact selected weights, setups and latent caches. Keep
those files backed up separately; code alone cannot regenerate the same trained
weights. For inference in another checkout, set `RUN` to the existing transition
directory, or copy the run while preserving its component links and data paths.
Recorded analysis/calibration identities also contain paths: use a fresh output
directory after moving artifacts, and regenerate path-dependent diagnostics.

The initial snapshot commit preserves the original experiment scripts verbatim.
The portable scripts fit identical preprocessing from data and initialize new
seeded weights instead of requiring the ancestor experiment's epoch-zero files.
They reproduce the recipe, not the original optimization trajectory.

## Interpreting the diagnostics

ENSO ACFs, spectra and spread are calculated **per member**, then summarized.
Generated members have their time-matched ensemble mean removed; deterministic
AE reconstructions use the reference ensemble mean. This is not an ACF of the
ensemble-mean trajectory. Finite-ensemble corrections are recorded in products.

Global means and the scalar Niño3.4/NAO/QBO indices use native-resolution fields.
The extended mode/teleconnection and spatial band-variance caches use 5°
area-weighted averages after native decoding. PDO is fitted on those coarse SST
fields. Variance of a spatial average differs from average native-grid variance;
do not interpret these maps as gridpoint-scale fidelity. The earlier global
climate/forced-response comparison uses native-grid maps.

Validation includes exact CPU inference parity with the original selected model,
fresh preprocessing parity for all 24 variables, tiny end-to-end AE/DiT training,
posterior-mean caches, correlated noise, checkpoint export and exact resume.
Those checks do not substitute for independent training-seed/member experiments
or resolve high-forcing extrapolation.
