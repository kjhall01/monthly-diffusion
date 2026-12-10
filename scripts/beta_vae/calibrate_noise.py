"""Fit one AR(1) noise timescale per component from 1966–2006 encoded states.

Use saved diffusion coordinates. Remove each coordinate's monthly climatology
and linear trend for this diagnostic only; diffusion still sees the original
cached latents. Match pooled lag-one correlation with exp(-1 / tau_months).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.checkpoints import load_latents, file_digest
from workflows.analysis.latent_memory import (
    anomaly_variants,
    correlation,
    equivalent_tau,
    block_interval,
)
from workflows.analysis.model_comparison import guard_cache

RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
OUTPUT = RUN / "analysis/latent_memory"
TREATMENT = "monthly_and_trend_removed"
OUTPUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
record = dict(
    source_run=str(RUN),
    training_period=["1966-01", "2006-12"],
    treatment=TREATMENT,
    method="Pooled node/channel lag-one correlation in saved diffusion units; tau=-1/log(rho1), months",
    calibration_only="Month/trend removal estimates tau; cached diffusion targets are unchanged",
    components={},
)
rows, acfs = [], []
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
for ax, component, standard_tau in zip(axes, ("atmosphere", "ocean"), (0.5, 6.0)):
    cache = load_latents(RUN, component)
    dates = pd.DatetimeIndex(cache["training_time"].values)
    if not dates.to_period("M").equals(pd.period_range("1966-01", "2006-12", freq="M")):
        raise ValueError("Expected complete monthly training period 1966–2006")
    variants = anomaly_variants(
        cache["training"].double().numpy(), dates.month.to_numpy()
    )
    for treatment, values in variants.items():
        rho = float(correlation(values))
        tau = float(equivalent_tau(rho))
        bounds, tau_bounds = block_interval(values)
        rows.append(
            dict(
                component=component,
                treatment=treatment,
                rho1=rho,
                tau_months=tau,
                tau_low=tau_bounds[0],
                tau_high=tau_bounds[1],
            )
        )
        if treatment == TREATMENT:
            if not np.isfinite(tau) or tau <= 0:
                raise ValueError(
                    f"{component}: rho={rho} has no positive AR(1) timescale"
                )
            record["components"][component] = dict(
                tau_months=tau,
                rho1=rho,
                tau_interval_95=tau_bounds.tolist(),
                model_digest=cache["model_digest"],
                setup_digest=cache["setup_digest"],
                latent_cache_digest=file_digest(RUN / component / "latents.pt"),
            )
            lags = np.arange(37)
            acf = np.array([correlation(values, lag=int(lag)) for lag in lags])
            acfs.extend(
                dict(component=component, lag_months=int(lag), acf=float(r))
                for lag, r in zip(lags, acf)
            )
            ax.plot(lags, acf, color="black", label="Encoded residual ACF")
            ax.plot(
                lags,
                np.exp(-lags / standard_tau),
                label=f"Standard noise: {standard_tau:g} months",
            )
            ax.plot(
                lags,
                np.exp(-lags / tau),
                ls="--",
                label=f"Calibrated noise: {tau:.3f} months",
            )
            ax.axhline(0, color="gray", lw=0.7)
            ax.set(
                title=component.capitalize(),
                xlabel="Lag (months)",
                ylabel="Correlation",
                ylim=(-0.3, 1.03),
            )
            ax.legend(frameon=False, fontsize=9)
            ax.grid(alpha=0.2)
            print(
                f"{component}: rho1={rho:.9f}, tau={tau:.9f} months; conditional 95% interval {tau_bounds}",
                flush=True,
            )
# Fail rather than silently change a calibration after a diffusion run starts.
guard_cache(OUTPUT / "calibration.json", record)
pd.DataFrame(rows).to_csv(OUTPUT / "summary.csv", index=False)
pd.DataFrame(acfs).to_csv(OUTPUT / "acf.csv", index=False)
fig.suptitle(
    "Training-latent memory and matched AR(1) noise\nMonthly climatology and linear trend removed for calibration only"
)
fig.savefig(OUTPUT / "noise_calibration.png", dpi=180)
plt.close(fig)
print(OUTPUT / "calibration.json", flush=True)
