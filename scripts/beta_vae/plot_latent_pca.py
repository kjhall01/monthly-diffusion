"""Compare the completed VAEs' posterior-mean latent geometry with the controls."""

import logging
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workflows.analysis.latent_pca import compare_latent_pca
from workflows.run_files import check_script_arguments

RUN = ROOT / "runs/vae_enso"
RUNS = {"vae": RUN}
LABELS = {"vae": "Beta-VAE posterior means"}

check_script_arguments()
torch.set_num_threads(2)
logging.getLogger("fontTools").setLevel(logging.WARNING)
for remove, name in ((False, "latent_pca_month"), (True, "latent_pca_month_removed")):
    compare_latent_pca(
        RUNS,
        LABELS,
        RUN / "analysis" / name,
        remove_monthly=remove,
        note="Selected AEs; deterministic posterior means. PCA does not test autonomous dynamics.",
    )
