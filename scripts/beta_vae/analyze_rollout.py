"""Compare the autonomous DiT, deterministic VAE reconstruction and reference.

Decode once with decode_rollout.py, then read only compact monthly means and
annual maps. ENSO statistics are calculated per member after ensemble-mean
removal; the deterministic VAE uses the E3SM ensemble mean.
"""

import sys
import json
import logging
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.checkpoints import file_digest, model_identity
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.long_rollout import save_dataset
from workflows.analysis.dynamics_comparison import (
    global_comparison_series,
    plot_global_series,
)
from workflows.analysis.ensemble_enso import compare_ensemble_enso
from workflows.analysis.enso_dynamics import BOXES
from workflows.analysis.lim_comparison import plot_teleconnection_panels
from workflows.analysis.spatial import (
    weighted_mean,
    weighted_rmse,
    weighted_pattern_correlation,
)

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUN = AE_RUN / "transition_factorized_2blocks"
OUTPUT = RUN / "analysis"
ARCHIVE = RUN / "ar_latents_1966_2100_31nfe"
BASELINE = (1966, 2006)
PAST, FUTURE = (1966, 1995), (2071, 2100)
PERIODS = (PAST, (1971, 1995), FUTURE)  # Also exclude the first five rollout years.
MAP_VARIABLES = [
    "sst",
    "t2m",
    "mtpr",
    "ssh",
    "mld",
    "d20",
    "ohc300",
    "ohc700_minus_ohc300",
    "sic",
    "ssrd",
    "sss",
    "olr",
]
LABELS = {
    "reference": "E3SM reference",
    "ae": "VAE posterior mean",
    "diffusion": "Two-block DiT · 31 NFE",
}
COLORS = {"reference": "black", "ae": "#22834c", "diffusion": "#327bc3"}

logging.basicConfig(level=logging.WARNING)
logging.getLogger("fontTools").setLevel(logging.WARNING)
OUTPUT.mkdir(parents=True, exist_ok=True)
lock = (OUTPUT / "analysis.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
record = json.loads((OUTPUT / "decode_identity.json").read_text())
reconstruction = json.loads(
    (AE_RUN / "ae_reconstruction/reconstruction.json").read_text()
)
if (
    record["models"]["diffusion"] != model_identity(RUN, diffusion=True)
    or reconstruction["models"] != model_identity(AE_RUN)
    or record["rollouts"]["diffusion"] != file_digest(ARCHIVE / "identity.json")
    or record["reconstruction"]
    != file_digest(AE_RUN / "ae_reconstruction/reconstruction.json")
    or record["ae_analysis"] != file_digest(AE_RUN / "analysis/ae/identity.json")
    or record["map_variables"] != MAP_VARIABLES
    or record["periods"] != [list(BASELINE), list(PAST), list(FUTURE)]
):
    raise ValueError("Models, archive or analysis definitions changed since decoding")
decode_identity = file_digest(OUTPUT / "decode_identity.json")
reference_boxes_path = (
    AE_RUN / "analysis/ae/enso_ensemble_mean/reference_ensemble_raw_sst_boxes.nc"
)
ae_boxes_path = AE_RUN / "analysis/ae/enso/reconstruction_raw_sst_boxes.nc"
variables = [v for group in reconstruction["variables"].values() for v in group]
guard_cache(
    OUTPUT / "comparison_identity.json",
    dict(
        decoded=decode_identity,
        reference_boxes=file_digest(reference_boxes_path),
        ae_boxes=file_digest(ae_boxes_path),
        ae_products={
            f"{v}_{kind}": file_digest(AE_RUN / f"analysis/ae/{v}_{kind}.nc")
            for v in variables
            for kind in ("series", "maps")
        },
        periods=PERIODS,
        baseline=BASELINE,
        climate_reference="E3SM member 1, same as the deterministic reconstruction",
        enso_reference="Five E3SM members; statistics per member, then summarized",
    ),
)
identity = file_digest(OUTPUT / "comparison_identity.json")

pieces = []
annual = {}
for year in range(PAST[0], FUTURE[1] + 1):
    digest = file_digest(ARCHIVE / f"year-{year}.pt")
    series = xr.load_dataset(OUTPUT / "series_cache/diffusion" / f"{year}.nc")
    if (
        series.attrs.get("identity_sha256") != decode_identity
        or series.attrs.get("latent_sha256") != digest
    ):
        raise ValueError(f"Changed decoded series: {year}")
    pieces.append(series)
    if year <= BASELINE[1] or year >= FUTURE[0]:
        maps = xr.load_dataset(OUTPUT / "annual_maps/diffusion" / f"{year}.nc")
        if (
            maps.attrs.get("identity_sha256") != decode_identity
            or maps.attrs.get("latent_sha256") != digest
        ):
            raise ValueError(f"Changed annual maps: {year}")
        # Accumulate only three period means, rather than retaining all maps.
        for name, years in (
            ("climatology", BASELINE),
            ("past", PAST),
            ("future", FUTURE),
        ):
            if years[0] <= year <= years[1]:
                weight = 1 / (years[1] - years[0] + 1)
                annual[name] = (
                    annual[name] + maps * weight if name in annual else maps * weight
                )
raw = xr.concat(pieces, "time")
np.testing.assert_array_equal(
    raw.time, pd.date_range(f"{PAST[0]}-01", f"{FUTURE[1]}-12", freq="MS")
)

means = {"reference": {}, "ae": {}, "diffusion": raw[variables]}
for variable in variables:
    ds = xr.load_dataset(AE_RUN / f"analysis/ae/{variable}_series.nc").sel(
        time=raw.time
    )
    for name, key in (("reference", "reference"), ("ae", "generated")):
        means[name][variable] = ds[f"{key}_global_mean"].assign_attrs(
            units=ds.attrs["units"]
        )
for source in ("reference", "ae"):
    means[source] = xr.Dataset(means[source])
series = global_comparison_series(means, BASELINE)
series.attrs.update(
    identity_sha256=identity,
    interpretation="VAE reconstructs observed states; DiT members evolve autonomously from November/December 1965",
)
save_dataset(series, OUTPUT / "global_mean_comparison.nc")
plot_global_series(
    series,
    variables,
    {**LABELS, "reference": "E3SM member 1"},
    COLORS,
    OUTPUT,
    baseline=BASELINE,
)
print("Saved global means and anomalies for all variables", flush=True)

reference_boxes = xr.load_dataset(reference_boxes_path)
ae_boxes = xr.load_dataset(ae_boxes_path)
compare_ensemble_enso(
    {"reference": reference_boxes, "ae": ae_boxes, "diffusion": raw[list(BOXES)]},
    OUTPUT / "enso_comparison",
    PERIODS,
    LABELS,
    COLORS,
    reference_ensemble=reference_boxes,
    external_mean_sources=("ae",),
    segment_months=240,
    max_lag=120,
)
print("Saved ENSO distributions, spectra, ACFs and seasonal phase locking", flush=True)

fields, rows = {}, []
for variable in MAP_VARIABLES:
    ae = xr.load_dataset(AE_RUN / f"analysis/ae/{variable}_maps.nc")
    scale = 86400 if variable == "mtpr" else 1e-9 if variable.startswith("ohc") else 1
    units = series[f"reference_{variable}_mean"].attrs["units"]
    support = np.isfinite(annual["climatology"][variable]).all("member")
    support &= np.isfinite(annual["past"][variable]).all("member") & np.isfinite(
        annual["future"][variable]
    ).all("member")
    support &= ae.valid_months == len(reconstruction["times"])
    if not bool(support.any()):
        raise ValueError(f"No common complete spatial support for {variable}")
    members = {}
    fields[variable] = {}
    for source in LABELS:
        fields[variable][source] = {}
        for kind in ("climatology", "change"):
            if source == "diffusion":
                value = (
                    annual["climatology"][variable]
                    if kind == "climatology"
                    else annual["future"][variable] - annual["past"][variable]
                )
            else:
                prefix = "generated" if source == "ae" else "reference"
                suffix = "climatology" if kind == "climatology" else "response"
                value = ae[f"{prefix}_{suffix}"]
            value = (value * scale).where(support).assign_attrs(units=units)
            members[f"{source}_{kind}"] = value
            fields[variable][source][kind] = (
                value.mean("member") if "member" in value.dims else value
            )
        row = dict(variable=variable, source=source, units=units)
        for kind in ("climatology", "change"):
            value, truth = (
                fields[variable][source][kind],
                fields[variable]["reference"][kind],
            )
            row[f"{kind}_global_mean"] = float(weighted_mean(value))
            row[f"{kind}_bias"] = float(weighted_mean(value - truth))
            row[f"{kind}_rmse"] = float(weighted_rmse(value, truth))
            row[f"{kind}_pattern_correlation"] = float(
                weighted_pattern_correlation(value, truth)
            )
        changes = weighted_mean(members[f"{source}_change"])
        row.update(
            change_member_min=float(changes.min()),
            change_member_max=float(changes.max()),
        )
        rows.append(row)
    save_dataset(
        xr.Dataset(members)
        .assign(complete_support=support)
        .assign_attrs(
            units=units,
            identity_sha256=identity,
            climatology=str(BASELINE),
            response=f"{FUTURE} minus {PAST}",
        ),
        OUTPUT / "maps" / f"{variable}.nc",
    )
pd.DataFrame(rows).to_csv(OUTPUT / "climate_metrics.csv", index=False)
for first in range(0, len(MAP_VARIABLES), 4):
    names = MAP_VARIABLES[first : first + 4]
    units = [series[f"reference_{v}_mean"].attrs["units"] for v in names]
    for kind, title, symmetric in (
        ("climatology", "1966–2006 climatology", False),
        ("change", "2071–2100 minus 1966–1995", True),
    ):
        plot_teleconnection_panels(
            names,
            list(LABELS.values()),
            [[fields[v][s][kind] for s in LABELS] for v in names],
            units,
            OUTPUT / "maps" / f"{kind}_{first // 4 + 1}",
            title,
            symmetric=symmetric,
        )
        plot_teleconnection_panels(
            names,
            [LABELS[s] for s in ("ae", "diffusion")],
            [
                [
                    fields[v][s][kind] - fields[v]["reference"][kind]
                    for s in ("ae", "diffusion")
                ]
                for v in names
            ],
            units,
            OUTPUT / "maps" / f"{kind}_bias_{first // 4 + 1}",
            title + " · bias versus E3SM member 1",
        )
lock.close()
print(f"VAE / DiT / reference comparison complete: {OUTPUT}", flush=True)
