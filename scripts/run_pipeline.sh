#!/usr/bin/env bash
# Run from any directory after activating the Python environment.
# Edit the Python scripts' top-level paths/settings before starting a new case.
set -euo pipefail
cd "$(dirname "$0")/.."
python -u scripts/train_autoencoders.py
python -u scripts/beta_vae/plot_latent_pca.py
python -u scripts/beta_vae/generate_ae.py
python -u scripts/beta_vae/analyze_ae.py
python -u scripts/beta_vae/analyze_ae_enso.py
python -u scripts/beta_vae/calibrate_noise.py
python -u scripts/beta_vae/train_diffusion.py
python -u scripts/beta_vae/rollout.py
python -u scripts/beta_vae/decode_rollout.py
python -u scripts/beta_vae/analyze_rollout.py
python -u scripts/beta_vae/diagnose_enso_variance.py
python -u scripts/beta_vae/rollout_constant_co2.py
python -u scripts/beta_vae/analyze_constant_co2.py
python -u scripts/beta_vae/cache_climate_modes.py
python -u scripts/beta_vae/analyze_climate_modes.py
python -u scripts/beta_vae/cache_recharge_wind.py
python -u scripts/beta_vae/analyze_recharge_variance.py
