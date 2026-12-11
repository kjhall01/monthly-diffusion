"""Subprocess probe: run this identical file against the pinned and cleaned trees."""

import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--winner", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.root))
import numpy as np
import torch
import xarray as xr
from monthly_diffusion import Autoencoder, CoupledLatentDiffusion
from monthly_diffusion.mesh import build_mesh_hierarchy
from monthly_diffusion.preprocessing import Preprocessor, Variable, LatentNormalizer
from monthly_diffusion.rollout import month_features

try:
    from monthly_diffusion.losses import (
        reconstruction_mse,
        standard_normal_kl,
        rollout_loss,
    )
    from monthly_diffusion.calibration import (
        anomaly_variants,
        correlation,
        equivalent_tau,
    )
    from monthly_diffusion.sampler import refined_timesteps
except ImportError:
    from workflows.training.losses import (
        reconstruction_mse,
        standard_normal_kl,
        rollout_loss,
    )
    from workflows.analysis.latent_memory import (
        anomaly_variants,
        correlation,
        equivalent_tau,
    )
    from workflows.analysis.transition_ablation import refined_timesteps
from monthly_diffusion.checkpoints import load_latents
from monthly_diffusion.loading import load_models

torch.set_num_threads(2)
torch.manual_seed(1701)
result = {}
# Fitting parity, including nonlinear endpoints, ocean masks and channel scaling.
rng = np.random.default_rng(97)
time = xr.date_range("1966-01", periods=24, freq="MS")
lat = np.arange(-75, 90, 30.0)
lon = np.arange(15, 360, 30.0)
coords = dict(time=time, lat=lat, lon=lon)
raw = rng.uniform(size=(24, len(lat), len(lon)))
raw[:, :, 0] = np.nan
physical = xr.Dataset(dict(sic=(("time", "lat", "lon"), raw)), coords=coords)
physical.sic.values[:, :, 1] = 0.0
physical.sic.values[:, :, 2] = 1.0
statics = xr.Dataset(
    dict(
        phi_s=(("lat", "lon"), rng.normal(size=raw.shape[1:])),
        lsm=(("lat", "lon"), np.zeros(raw.shape[1:])),
    ),
    coords=dict(lat=lat, lon=lon),
)
forcing = xr.DataArray(np.linspace(330, 360, 24), dims="time", coords=dict(time=time))
pp = Preprocessor(
    [Variable("sic", "ocean", "dimensionless", "logit", 1.0, 1.0e-4)],
    co2_transform="log_ratio",
    gridpoint_scaling="local",
    mask_constant_cells=False,
)
pp.fit_component(physical, "ocean", statics, forcing)
result["fitted_physical"] = {
    k: torch.as_tensor(np.asarray(pp.stats["sic"][k]).copy())
    for k in ("center", "std", "mask")
}
result["fitted_physical"]["encoded"] = torch.from_numpy(
    pp.encode(physical, "ocean").sic.values
)
result["fitted_physical"]["inverse"] = torch.from_numpy(
    pp.decode(pp.encode(physical, "ocean"), "ocean").sic.values
)
z = torch.tensor(rng.normal(size=(24, 12, 4)), dtype=torch.float32)
normalizer = LatentNormalizer().fit(z)
result["fitted_latent"] = (
    normalizer.mean,
    normalizer.std,
    normalizer.normalize(z),
    normalizer.denormalize(z),
)
if args.winner:
    run = args.winner / "transition_factorized_2blocks"
    model = load_models(run, device="cpu", batch_size=2)
    # Use identical synthetic physical fields on the actual production grid.
    # They cover dry cells and transformed variables without reading a huge member.
    dates = xr.DataArray(xr.date_range("2000-11", periods=2, freq="MS"), dims="time")
    fields = []
    from monthly_diffusion.preprocessing import inverse_transform

    for component in ("atmosphere", "ocean"):
        pp = getattr(model.autoencoder, component).preprocessor
        variables = {}
        for spec in pp.variables:
            stats = pp.stats[spec.name]
            x = (stats["center"] + stats["std"] * 0.1).broadcast_like(
                model.statics.phi_s
            )
            x = xr.concat([x, x + stats["std"] * 0.03], dim=dates.rename("time"))
            raw = inverse_transform(x, spec).where(stats["mask"])
            raw.attrs["units"] = spec.units
            variables[spec.name] = raw
        fields.append(xr.Dataset(variables))
    # Canonical source metadata is checked by the physical adapter.
    for ds, component in zip(fields, ("atmosphere", "ocean")):
        ds.attrs = model.preprocessor.source_attrs[component]
    result["means"] = tuple(
        torch.from_numpy(z.values.copy()) for z in model.encode(*fields, co2=350.0)
    )
    decoded = model.decode(*model.encode(*fields, co2=350.0), co2=350.0)
    result["decoded"] = {
        v: torch.from_numpy(ds[v].values.copy()) for ds in decoded for v in ds
    }
    for component, ds in zip(("atmosphere", "ocean"), fields):
        pp = getattr(model.autoencoder, component).preprocessor
        result["preprocessed_" + component] = {
            k: torch.from_numpy(v.values.copy())
            for k, v in pp.encode(ds, component).data_vars.items()
        }
        cache = load_latents(args.winner, component)
        residual = anomaly_variants(
            cache["training"].double().numpy(), cache["training_time"].dt.month.values
        )["monthly_and_trend_removed"]
        result["tau_" + component] = float(equivalent_tau(correlation(residual)))
    transition = model.transition.requires_grad_(True)
else:
    geometry = build_mesh_hierarchy(
        nlat=18, nlon=36, mesh_levels=(1, 0), rotation_degrees=(17, 23, 11)
    )
    torch.manual_seed(1701)
    statics = torch.randn(2, 18, 36)
    fields = torch.randn(2, 2, 18, 36)
    months = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    co2 = torch.tensor([[0.2], [0.3]])
    for wet in (False, True):
        ae = Autoencoder(
            2,
            geometry,
            (18, 36),
            statics=statics,
            width=8,
            latent_channels=4,
            refiners=(1, 1),
            refiner_mlp_ratio=0,
            film_month_width=16,
            film_month_depth=3,
            film_co2_width=16,
            film_co2_depth=2,
            transfer_bypass=True,
            condition_transfers=True,
            residual_film_only=True,
            mask_policy="support",
            mask_aware=wet,
            variational=True,
        )
        state = fields.clone()
        if wet:
            state[:, :, :, :12] = torch.nan
        prediction, mu, lv = ae.sample_reconstruction(state, months, co2)
        loss = reconstruction_mse(
            prediction, state, torch.arange(-85, 90, 10.0)
        ).mean() + 0.01 * standard_normal_kl(mu, lv)
        loss.backward()
        result[f"ae_{wet}"] = {
            "state": {k: v.detach() for k, v in ae.state_dict().items()},
            "mean": mu.detach(),
            "logvar": lv.detach(),
            "decoded": prediction.detach(),
            "loss": loss.detach(),
            "grad": {k: v.grad for k, v in ae.named_parameters()},
        }
    transition = CoupledLatentDiffusion(
        width=8,
        depth=2,
        n_heads=2,
        n_latent_tokens=12,
        time_embedding_channels=8,
        calendar_width=16,
        denoiser="factorized_frozen_dit",
        condition_on_co2=True,
        co2_transform="log_ratio",
        atmosphere_tau=0.52,
        ocean_tau=3.03,
    )
    result["transition_weights"] = {
        k: v.detach().clone() for k, v in transition.state_dict().items()
    }
# Exact three-step loss and gradients, including attached sampled histories.
torch.manual_seed(42)
n = transition.n_latent_tokens
atmosphere = torch.randn(2, 5, n, 4, requires_grad=True)
ocean = torch.randn(2, 5, n, 4, requires_grad=True)
dates = xr.DataArray(xr.date_range("1999-11", periods=5, freq="MS"), dims="time")
months = month_features(dates)[None].expand(2, -1, -1)
co2 = torch.tensor([[350.0, 351.0, 352.0, 353.0, 354.0]]).expand(2, -1)
loss = rollout_loss(
    transition, atmosphere, ocean, months, co2=co2, match_rollout_noise=True
)
loss.total.backward()
result["loss"] = loss.total.detach()
result["score"] = loss.transition.detach()
result["gradients"] = {k: v.grad for k, v in transition.named_parameters()}
result["input_gradients"] = (atmosphere.grad, ocean.grad)
transition.eval()
transition.sampler_timesteps = tuple(refined_timesteps(5).tolist())
result["eval_timesteps"] = transition.sampler_timesteps
calendar = torch.cat((months[:, 1], months[:, 0], months[:, 2]), -1)
ah = torch.cat((atmosphere[:, 1], atmosphere[:, 0]), -1).detach()
oh = torch.cat((ocean[:, 1], ocean[:, 0]), -1).detach()
result["sample"] = transition.sample(calendar, ah, oh, co2=352.0)
torch.save(result, args.output)
print(args.output)
