"""Compare the completed VAEs' posterior-mean latent geometry with the controls."""

import logging
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workflows.analysis.latent_pca import compare_latent_pca
from workflows.run_files import check_script_arguments

RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUNS = dict(
    vae=RUN,
    baseline=ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64",
    half_ice=ROOT / "runs/ocean_mask_ice_ablation/support_half_ice/ae",
    frozen=ROOT / "runs/frozen_e3sm_inputs_exact",
)
LABELS = dict(
    vae="Beta-VAE 0.01 posterior means",
    baseline="Matched unregularized AE",
    half_ice="Half-ice winner",
    frozen="Original frozen",
)

check_script_arguments()
torch.set_num_threads(2)
logging.getLogger("fontTools").setLevel(logging.WARNING)
for remove, name in ((False, "latent_pca_month"), (True, "latent_pca_month_removed")):
    compare_latent_pca(
        RUNS,
        LABELS,
        RUN / "analysis" / name,
        remove_monthly=remove,
        note="Completed selected AEs; deterministic posterior means. Half-ice and frozen share atmosphere weights. PCA does not test autonomous dynamics.",
    )
