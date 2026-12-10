"""Compare completed runs using one reference domain, chronology, and baseline.

This reads existing physical outputs, never loads a network for inference. Older
time-series products are reused only when their reference means and spatial
support agree with the study. Other fields are reduced directly from the archive.
"""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr
import zarr

from monthly_diffusion.checkpoints import file_digest, model_identity
from workflows.analysis.long_rollout import save_dataset


@dataclass(frozen=True)
class Run:
    key: str
    label: str
    directory: Path
    color: str
    training: str = "1966–2006"
    study: bool = False


PERIOD = slice("1851", "2100")
BASELINE = slice("1966", "2006")
EARLY = slice("1851", "1880")
LATE = slice("2070", "2100")


def check_months(values, expected):
    actual = pd.DatetimeIndex(values).to_period("M")
    wanted = pd.DatetimeIndex(expected).to_period("M")
    if not actual.equals(wanted):
        raise ValueError("Dates differ or months are missing/duplicated")


def guard_cache(path, record):
    """Do not silently reuse results if the model or source products changed."""
    text = json.dumps(record, sort_keys=True, indent=2)
    if path.exists() and json.loads(path.read_text()) != json.loads(text):
        raise ValueError(
            f"Source identity changed; choose a new output directory: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


def archive_record(run, kind):
    if run.study:
        relative = (
            "analysis/ae/identity.json" if kind == "ae" else "rollout/forecast.json"
        )
    else:
        relative = (
            "ae_reconstruction/reconstruction.json"
            if kind == "ae"
            else "ar_rollout/forecast.json"
        )
    path = run.directory / relative
    record = json.loads(path.read_text())
    identity = model_identity(run.directory, diffusion=kind == "ar")
    if record["models" if kind == "ae" else "run_identity"] != identity:
        raise ValueError(
            f"Archive does not match selected checkpoints: {run.directory}"
        )
    return path, record


def comparable_summary(folder, name, kind, reference, support):
    """A changing validity mask can change a global mean even on the same grid."""
    series_file, maps_file = folder / f"{name}_series.nc", folder / f"{name}_maps.nc"
    if not series_file.exists() or not maps_file.exists():
        return None
    series, maps = xr.load_dataset(series_file), xr.load_dataset(maps_file)
    mask = support[name].values.astype(bool)
    if kind == "ae":
        same_mask = np.array_equal(
            maps.valid_months, len(series.time) * mask.astype(int)
        )
    else:
        old_mask = np.isfinite(maps.reference_climatology) & np.isfinite(
            maps.generated_climatology
        )
        same_mask = np.array_equal(old_mask, mask)
    old_reference = series.reference_global_mean.sel(time=PERIOD)
    check_months(old_reference.time.values, reference.time.values)
    same_reference = np.allclose(old_reference, reference[name], rtol=2e-7, atol=1e-10)
    if not same_mask or not same_reference:
        return None
    values = series.generated_global_mean.sel(time=PERIOD)
    if "member" in values.dims:
        if values.sizes["member"] != 1:
            raise ValueError("This comparison expects one rollout member")
        values = values.isel(member=0, drop=True)
    values = values.assign_coords(time=reference.time).rename(name)
    return values, [series_file, maps_file]


def reduce_shard(path, names, support, expected_times):
    group = zarr.open_consolidated(str(path), mode="r")
    for coord in ("lat", "lon"):
        np.testing.assert_allclose(group[coord][:], support[coord].values, atol=1e-7)
    time_array = group["time"]
    decoded = xr.coding.times.decode_cf_datetime(
        time_array[:],
        time_array.attrs["units"],
        time_array.attrs.get("calendar", "standard"),
    )
    check_months(decoded, expected_times)
    latitude_weights = np.cos(np.deg2rad(support.lat.values.astype(float)))[:, None]
    output = {}
    for name in names:
        values = group[name][:].reshape(-1, len(support.lat), len(support.lon))
        mask = support[name].values.astype(bool)
        if len(values) != len(expected_times) or not np.isfinite(values[:, mask]).all():
            raise ValueError(
                f"Missing values on the fixed reference domain: {path}/{name}"
            )
        weights = latitude_weights * mask
        output[name] = (
            "time",
            (np.where(mask, values, 0) * weights).sum((1, 2)) / weights.sum(),
        )
    return xr.Dataset(output, coords={"time": expected_times})


def load_curves(run, kind, reference, support, support_file, forcing, output):
    """Return small monthly physical-unit means; yearly caches make this resumable."""
    record_path, record = archive_record(run, kind)
    provenance = {
        "archive": str(record_path),
        "archive_sha256": file_digest(record_path),
    }
    if not (run.study and kind == "ae"):
        times = record["times" if kind == "ae" else "valid_times"]
        co2 = forcing.sel(time=pd.DatetimeIndex(times))
        np.testing.assert_allclose(record["co2_ppm"], co2.values, rtol=1e-6, atol=1e-4)
    if run.study:
        expected_hash = record[
            "support" if kind == "ae" else "evaluation_support_sha256"
        ]
        if expected_hash != file_digest(support_file):
            raise ValueError(f"Different study support: {run.key}")
        path = run.directory / f"analysis/{kind}_global_means.nc"
        data = xr.load_dataset(path).sel(time=PERIOD)
        data = (
            data.sel(scenario="prescribed", drop=True)
            if kind == "ae"
            else data.isel(member=0, drop=True)
        )
        data = data[[name for name in reference if name in data]]
        provenance["summary"] = {str(path): file_digest(path)}
    else:
        names = (
            [name for component in record["variables"].values() for name in component]
            if kind == "ae"
            else [item["name"] for item in record["config"]["variables"]]
        )
        folder = run.directory / f"analysis/{kind}"
        reused, missing, hashes = {}, [], {}
        for name in names:
            result = comparable_summary(folder, name, kind, reference, support)
            if result is None:
                missing.append(name)
            else:
                reused[name], paths = result
                hashes.update({str(p): file_digest(p) for p in paths})
        provenance.update(reused_summaries=hashes, reduced_from_archive=missing)
        cache = output / "cache" / f"{kind}_{run.key}"
        guard_cache(
            cache / "identity.json",
            dict(provenance, support_sha256=file_digest(support_file)),
        )
        reduced = []
        print(
            f"{kind.upper()} {run.label}: reuse {len(reused)}, reduce {len(missing)} fields",
            flush=True,
        )
        if missing:
            for year in range(1851, 2101):
                target = cache / f"{year}.nc"
                times = reference.sel(time=str(year)).time.values
                if not target.exists():
                    if kind == "ae":
                        path = run.directory / f"ae_reconstruction/year-{year}.zarr"
                        year_data = reduce_shard(path, missing, support, times)
                    else:
                        months = []
                        for month in range(12):
                            step = (year - 1851) * 12 + month + 1
                            path = run.directory / f"ar_rollout/month-{step:06d}.zarr"
                            months.append(
                                reduce_shard(
                                    path, missing, support, times[month : month + 1]
                                )
                            )
                        year_data = xr.concat(months, dim="time")
                    save_dataset(year_data, target)
                reduced.append(xr.load_dataset(target))
                if year % 50 == 0:
                    print(f"  {run.key}: through {year}", flush=True)
        data = xr.Dataset(reused)
        if reduced:
            data = xr.merge([data, xr.concat(reduced, dim="time")], join="exact")
    check_months(data.time.values, reference.time.values)
    if not all(np.isfinite(v).all() for v in data.data_vars.values()):
        raise ValueError(f"Non-finite means: {run.key}")
    data = data.assign_coords(time=reference.time)
    for name in data:
        data[name].attrs = reference[name].attrs.copy()
    # Independently check reused summaries against physical archive samples at
    # both ends of the record. This also catches an accidentally stale summary.
    if not run.study:
        for year, month in ((1851, 1), (2100, 12)):
            if kind == "ae":
                times = reference.sel(time=str(year)).time.values
                path = run.directory / f"ae_reconstruction/year-{year}.zarr"
            else:
                times = reference.sel(time=f"{year}-{month:02d}").time.values
                step = (year - 1851) * 12 + month
                path = run.directory / f"ar_rollout/month-{step:06d}.zarr"
            direct = reduce_shard(path, list(data), support, times)
            for name in data:
                np.testing.assert_allclose(
                    data[name].sel(time=times),
                    direct[name],
                    rtol=1e-6,
                    atol=1e-9,
                    err_msg=f"Archived field and summary disagree: {run.key}/{name}",
                )
    return data, provenance


def anomalies(values):
    climatology = values.sel(time=BASELINE).groupby("time.month").mean("time")
    if climatology.sizes["month"] != 12:
        raise ValueError("Incomplete anomaly baseline")
    return values.groupby("time.month") - climatology


def climate_metrics(curves, reference, kind):
    """Climate means and changes, not phase-matched weather errors for rollouts."""
    rows = []
    for key, data in curves.items():
        for name in data:
            generated, target = data[name], reference[name]
            response = float(
                generated.sel(time=LATE).mean() - generated.sel(time=EARLY).mean()
            )
            ref_response = float(
                target.sel(time=LATE).mean() - target.sel(time=EARLY).mean()
            )
            row = dict(
                kind=kind,
                model=key,
                variable=name,
                units=target.attrs.get("units", ""),
                response=response,
                reference_response=ref_response,
                response_error=response - ref_response,
            )
            for label, period in (
                ("baseline", BASELINE),
                ("future", slice("2025", "2100")),
                ("late", LATE),
            ):
                row[f"{label}_bias"] = float(
                    (generated - target).sel(time=period).mean()
                )
            if kind == "ae":
                row["future_global_mean_rmse"] = float(
                    np.sqrt(
                        (
                            (generated - target).sel(time=slice("2025", "2100")) ** 2
                        ).mean()
                    )
                )
            rows.append(row)
    return pd.DataFrame(rows)


TITLES = {
    "t2m": "Near-surface temperature",
    "sst": "Sea-surface temperature",
    "sss": "Sea-surface salinity",
    "mtpr": "Precipitation",
    "ssh": "Sea-surface height",
    "mld": "Mixed-layer depth",
    "ohc300": "Ocean heat content, 0–300 m",
    "sic": "Sea-ice concentration",
    "sivol": "Equivalent sea-ice thickness",
    "d20": "20°C isotherm depth",
    "ohc700_minus_ohc300": "Ocean heat content, 300–700 m",
    "sfcWind": "Surface wind speed",
    "tcwv": "Column water vapour",
    "mslp": "Sea-level pressure",
    "olr": "Outgoing longwave radiation",
    "z500": "500 hPa geopotential",
    "tau300_700": "300–700 hPa geopotential thickness",
    "t850": "850 hPa temperature",
    "t500": "500 hPa temperature",
    "u200": "200 hPa zonal wind",
    "v200": "200 hPa meridional wind",
    "u50": "50 hPa zonal wind",
    "ssrd": "Downward shortwave radiation",
    "tau_x": "Zonal surface stress",
    "tau_y": "Meridional surface stress",
    "ssru": "Upward shortwave radiation",
    "strd": "Downward longwave radiation",
    "stru": "Upward longwave radiation",
    "tcc": "Total cloud cover",
    "hfls": "Latent heat flux",
    "hfss": "Sensible heat flux",
    "evspsbl": "Evaporation",
    "net_radiation": "Net surface radiation",
}


def display_units(name, native_units, quantity):
    factor, units = {
        "mtpr": (86400, "mm/day"),
        "evspsbl": (86400, "mm/day"),
        "mslp": (0.01, "hPa"),
        "ssh": (100, "cm"),
        "ohc300": (1e-9, "GJ/m²"),
        "ohc700_minus_ohc300": (1e-9, "GJ/m²"),
        "sic": (100, "%" if quantity == "mean" else "percentage points"),
        "tcc": (100, "%" if quantity == "mean" else "percentage points"),
    }.get(name, (1, native_units))
    units = {
        "m s-1": "m/s",
        "kg m-2": "kg/m²",
        "W m-2": "W/m²",
        "N m-2": "N/m²",
        "m2 s-2": "m²/s²",
        "degC": "°C",
    }.get(units, units)
    offset = 0
    if name in ("t2m", "t850", "t500") and quantity == "mean":
        offset, units = -273.15, "°C"
    if name == "sst" and quantity == "anomaly":
        units = "K"
    return factor, offset, units


def time_series_figure(reference, entries, names, title, quantity, columns=3, note=""):
    """Annual means are faint; complete centered 11-year means are bold."""
    import matplotlib.pyplot as plt

    rows = (len(names) + columns - 1) // columns
    compact = columns == 5
    fig, axes = plt.subplots(
        rows, columns, figsize=(20, 15) if compact else (16, 10), squeeze=False
    )
    legend_rows = (len(entries) + 3) // 3
    fig.subplots_adjust(
        left=0.065,
        right=0.985,
        bottom=0.19 if legend_rows > 2 else 0.15,
        top=0.865 if columns >= 4 else 0.89,
        wspace=0.30,
        hspace=0.44,
    )
    fig.text(0.065, 0.972, title, fontsize=21, weight="bold", va="top")
    description = (
        "Anomalies from each trajectory’s own 1966–2006 monthly climatology"
        if quantity == "anomaly"
        else "Absolute global means · baseline biases retained"
    )
    fig.text(
        0.065,
        0.936,
        description + "  |  thin: annual · bold: 11-year mean",
        fontsize=12,
        color="#444444",
    )
    for ax, name in zip(axes.flat, names):
        factor, offset, units = display_units(
            name, reference[name].attrs.get("units", ""), quantity
        )
        ax.axvspan(1966, 2006, color="#888888", alpha=0.075, lw=0)
        ax.axvline(2025, color="#777777", ls=":", lw=0.85)
        if quantity == "anomaly":
            ax.axhline(0, color="#aaaaaa", lw=0.6)
        for label, data, color, style in entries + [
            ("E3SMv2 reference", reference, "#111111", "-")
        ]:
            if name not in data:
                continue
            values = anomalies(data[name]) if quantity == "anomaly" else data[name]
            annual = values.groupby("time.year").mean() * factor + offset
            ax.plot(annual.year, annual, color=color, alpha=0.16, lw=0.6)
            smooth = annual.rolling(year=11, center=True, min_periods=11).mean()
            ax.plot(
                annual.year,
                smooth,
                color=color,
                ls=style,
                lw=2 if color == "#111111" else 1.65,
                label=label,
            )
        panel_title = (
            f"{name}\n{TITLES.get(name, name)}"
            if columns >= 4
            else f"{TITLES.get(name, name)} ({name})"
        )
        ax.set_title(
            panel_title,
            fontsize=9 if compact else 11,
            loc="left",
            pad=7,
        )
        ax.set_ylabel(units, fontsize=9 if compact else 10)
        ax.set_xlim(1851, 2100)
        ax.set_xticks([1851, 1900, 1950, 2000, 2050, 2100])
        ax.tick_params(labelsize=8 if compact else 9)
        ax.grid(axis="y", alpha=0.16)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#bbbbbb")
        ax.ticklabel_format(axis="y", useOffset=False)
    for ax in axes.flat[len(names) :]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    # Put the reference first in the legend, while drawing it last on the axes.
    handles, labels = handles[-1:] + handles[:-1], labels[-1:] + labels[:-1]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.061),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.065,
        0.039,
        "Fixed per-variable reference masks; cosine-latitude area weights. Shading: 1966–2006 baseline; dotted line: 2025.",
        fontsize=9,
        color="#555555",
    )
    fig.text(0.065, 0.018, note, fontsize=9, color="#555555")
    return fig


def rank_m3_rollouts(metrics, names):
    """Equal weight per variable and metric; raw physical units are never pooled."""
    frame = metrics[
        (metrics.kind == "ar")
        & metrics.model.str.startswith("m3_")
        & metrics.variable.isin(names)
    ].copy()
    for metric in ("late_bias", "response_error"):
        frame[metric + "_rank"] = frame.groupby("variable")[metric].transform(
            lambda s: s.abs().rank()
        )
    frame["mean_rank"] = frame[["late_bias_rank", "response_error_rank"]].mean(axis=1)
    summary = (
        frame.groupby("model")[["late_bias_rank", "response_error_rank", "mean_rank"]]
        .mean()
        .sort_values("mean_rank")
    )
    return frame, summary


def model_inventory(ae_runs, ar_runs):
    """Checkpoint metadata and actual transition parameter counts, without inference."""
    import torch
    from monthly_diffusion.checkpoints import load_checkpoint
    from monthly_diffusion.diffusion import CoupledLatentDiffusion

    torch.set_num_threads(1)
    rows = []
    for kind, runs in (("ae", ae_runs), ("ar", ar_runs)):
        for run in runs:
            components = ("atmosphere", "ocean") if kind == "ae" else ("diffusion",)
            for component in components:
                saved = load_checkpoint(run.directory / component / "model.pt")
                p, settings = saved["parameters"], saved["training_settings"]
                row = dict(
                    kind=kind,
                    model=run.key,
                    label=run.label,
                    training_period=run.training,
                    directory=str(run.directory),
                    component=component,
                    selected_epoch=saved["epoch"],
                    selected_validation_loss=saved["score"],
                    width=p["width"],
                    batch_size=settings["batch_size"],
                    co2=p.get("condition_on_co2", kind == "ae"),
                    jitter_ppm=settings.get("co2_jitter_ppm", 0),
                    jitter_target=settings.get("co2_jitter_target", "both"),
                    learning_rate=settings["learning_rate"],
                    ema_decay=settings.get("ema_decay"),
                )
                history_file = run.directory / component / "history.csv"
                if history_file.exists():
                    history = pd.read_csv(history_file)
                    row["completed_epochs"] = history.epoch.max()
                if kind == "ae":
                    row.update(
                        mesh="→".join(map(str, p["mesh_levels"])),
                        latent_channels=p["latent_channels"],
                        latent_nodes=10 * 4 ** p["mesh_levels"][-1] + 2,
                        refiners="/".join(map(str, p["refiners"])),
                    )
                else:
                    network = CoupledLatentDiffusion(**p)
                    row.update(
                        parameters=sum(
                            parameter.numel() for parameter in network.parameters()
                        ),
                        denoiser=p.get("denoiser", "dit"),
                        depth=p["depth"],
                        blocks_per_level=p.get("unet_blocks", np.nan),
                        latent_nodes=p["n_latent_tokens"],
                    )
                    del network
                rows.append(row)
    return pd.DataFrame(rows)


def overview_figure(inventory, ae_runs, ar_runs, chosen_unet):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 10))
    fig.text(0.05, 0.95, "Recent models · comparison guide", fontsize=25, weight="bold")
    fig.text(
        0.05,
        0.905,
        "All plots: E3SMv2 r1i1p1f1 · 1851–2100 · prescribed historical / SSP3-7.0 CO₂",
        fontsize=14,
    )
    columns = [
        "Autoencoder",
        "Training years",
        "Meshes",
        "Width",
        "Latent per component",
        "Selected epoch\natmos / ocean",
    ]
    rows = []
    for run in ae_runs:
        block = inventory[
            (inventory.kind == "ae") & (inventory.model == run.key)
        ].set_index("component")
        a, o = block.loc["atmosphere"], block.loc["ocean"]
        rows.append(
            [
                run.label,
                run.training,
                a.mesh,
                str(int(a.width)),
                f"{int(a.latent_nodes)} × {int(a.latent_channels)}",
                f"{int(a.selected_epoch)} / {int(o.selected_epoch)}",
            ]
        )
    ax = fig.add_axes([0.05, 0.565, 0.90, 0.28])
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        colWidths=[0.29, 0.14, 0.10, 0.07, 0.19, 0.21],
        bbox=[0, 0, 1, 1],
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_facecolor("#edf1f4")
            cell.set_text_props(weight="bold")
    columns = [
        "Latent transition",
        "Width / depth",
        "Parameters\ncoupled total",
        "Epoch",
        "Transition CO₂",
    ]
    rows = []
    for run in ar_runs:
        row = inventory[(inventory.kind == "ar") & (inventory.model == run.key)].iloc[0]
        depth = (
            f"{int(row.width)} / {int(row.depth)}"
            if row.denoiser
            in (
                "dit",
                "frozen_dit",
                "factorized_frozen_dit",
                "mesh_dit",
                "factorized_mesh_refiner",
                "low_rank_mlp",
            )
            else f"{int(row.width)} / {int(row.blocks_per_level)} block(s) per level"
        )
        label = run.label + (" *" if run.key == chosen_unet else "")
        rows.append(
            [
                label,
                depth,
                f"{row.parameters / 1e6:.2f} M",
                str(int(row.selected_epoch)),
                "10 ppm jitter + 10% dropout" if row.co2 else "None",
            ]
        )
    ax = fig.add_axes([0.05, 0.19, 0.90, 0.31])
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        colWidths=[0.31, 0.24, 0.13, 0.07, 0.25],
        bbox=[0, 0, 1, 1],
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_facecolor("#edf1f4")
            cell.set_text_props(weight="bold")
    lines = [
        "AEs: month + CO₂ FiLM; gridpoint centering / shared scaling; four latent channels. Jitter is 10 ppm during training only.",
        "The extra-field experiment reuses the standard 1966–2006 ocean AE. All M3 rollouts use the shared-jitter M3 AE pair.",
        "* U-Net selected by equal-variable ranks of late-century mean bias and forced-change error; all candidates are shown separately.",
        "One rollout member per model. Training exposure, width, conditioning and mesh differ; this is not a controlled mesh ablation.",
    ]
    for i, line in enumerate(lines):
        fig.text(0.05, 0.135 - i * 0.028, line, fontsize=10, color="#444444")
    return fig


def export_figures(
    output,
    reference,
    curves,
    ae_runs,
    ar_runs,
    common_names,
    extra_names,
    inventory,
    metrics,
):
    import html
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    focus = ["t2m", "sst", "mtpr", "ssh", "mld", "ohc300", "sic", "sivol", "d20"]
    per_variable, ranking = rank_m3_rollouts(metrics, common_names)
    per_variable.to_csv(output / "m3_rollout_selection_per_variable.csv", index=False)
    ranking.to_csv(output / "m3_rollout_selection.csv")
    chosen_unet = next(key for key in ranking.index if "unet" in key)
    # Keep the CO2-conditioned single-block model visible as well: its warming
    # response improves even though its aggregate 25-variable rank is lower.
    main_ar = [
        run
        for run in ar_runs
        if run.study or run.key in ("m3_dit", chosen_unet, "m3_unet_1")
    ]
    entries = lambda runs, kind: [
        (r.label, curves[kind][r.key], r.color, "-" if r.study else "--") for r in runs
    ]
    pages = []
    with PdfPages(output / "recent_models_comparison.pdf") as pdf:

        def save(fig, stem, caption):
            fig.savefig(output / f"{stem}.png", dpi=180, facecolor="white")
            fig.savefig(output / f"{stem}.pdf", facecolor="white")
            pdf.savefig(fig, facecolor="white")
            pages.append((stem, caption))
            plt.close(fig)
            print(f"Saved {stem}", flush=True)

        save(
            overview_figure(inventory, ae_runs, ar_runs, chosen_unet),
            "00_models",
            "Models and comparison conventions",
        )
        for kind, runs, prefix, title in (
            ("ae", ae_runs, "01", "Autoencoder reconstructions"),
            ("ar", main_ar, "02", "Free-running rollouts"),
        ):
            note = (
                "Observed reference states are encoded and reconstructed each month. The two 1966 ocean AE curves coincide."
                if kind == "ae"
                else "One free-running member per model; differences in individual year-to-year fluctuations are not forecast errors."
            )
            for quantity in ("anomaly", "mean"):
                fig = time_series_figure(
                    reference, entries(runs, kind), focus, title, quantity, note=note
                )
                save(
                    fig,
                    f"{prefix}_{kind}_focus_{quantity}",
                    f"{title} · key variables · {quantity}",
                )
        for kind, runs, prefix, title in (
            ("ae", ae_runs, "03", "Autoencoders · all common variables"),
            ("ar", main_ar, "04", "Rollouts · all common variables"),
        ):
            for quantity in ("anomaly", "mean"):
                fig = time_series_figure(
                    reference,
                    entries(runs, kind),
                    common_names,
                    title,
                    quantity,
                    columns=5,
                    note="Ocean means use the valid ocean domain; D20 uses only cells finite throughout the reference record.",
                )
                save(fig, f"{prefix}_{kind}_all_{quantity}", f"{title} · {quantity}")
        for quantity in ("anomaly", "mean"):
            fig = time_series_figure(
                reference,
                entries([r for r in ar_runs if not r.study], "ar"),
                focus,
                "M3 rollouts · all completed transition candidates",
                quantity,
                note="Same selected shared-jitter M3 AEs. U-Net block counts are per mesh level; DiT has four attention blocks.",
            )
            save(
                fig,
                f"05_m3_rollout_{quantity}",
                f"All completed M3 rollouts · {quantity}",
            )
        for quantity in ("anomaly", "mean"):
            extra_entries = [
                ("M2 extra fields · AE", curves["ae"]["m2_extra"], "#009E73", "-"),
                (
                    "M2 extra fields · rollout",
                    curves["ar"]["m2_extra"],
                    "#0072B2",
                    "--",
                ),
            ]
            fig = time_series_figure(
                reference,
                extra_entries,
                extra_names,
                "Additional atmospheric fields",
                quantity,
                columns=4,
                note="1966–2006 training. AE reconstruction and one free-running rollout; these fields are absent from the other models.",
            )
            save(
                fig,
                f"06_extra_fields_{quantity}",
                f"Additional atmospheric fields · {quantity}",
            )
    intro = (
        "Monthly global means use a fixed per-variable reference mask and cosine-latitude weights. "
        "Anomaly plots remove each trajectory’s own 1966–2006 monthly climatology; raw plots retain baseline biases. "
        "Thin lines are annual means; bold lines are centered 11-year means (full windows only). "
        "The common record is 1851–2100. Each rollout has one member. These figures compare climate trajectories, not phase-matched forecast skill. "
        "M3 AE candidates were screened by future spatial reconstruction RMSE. The highlighted U-Net is selected retrospectively "
        "on global-mean climate metrics, not ENSO or other variability skill. New width-96/depth-8 DiTs are excluded because complete rollouts are not available."
    )
    body = "\n".join(
        f'<section id="{stem}"><h2>{html.escape(caption)}</h2><a href="{stem}.pdf">PDF</a><a href="{stem}.png"><img loading="lazy" src="{stem}.png" alt="{html.escape(caption)}"></a></section>'
        for stem, caption in pages
    )
    links = " · ".join(
        f'<a href="{file}">{label}</a>'
        for file, label in [
            ("recent_models_comparison.pdf", "Complete PDF"),
            ("model_inventory.csv", "Model inventory"),
            ("global_mean_metrics.csv", "Climate metrics"),
            ("ae_global_means.nc", "AE monthly means"),
            ("ar_global_means.nc", "Rollout monthly means"),
            ("provenance.json", "Provenance"),
        ]
    )
    document = f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Recent model comparison</title><style>body{{font:17px/1.5 system-ui;max-width:1300px;margin:40px auto;padding:0 20px;color:#17212b}}img{{width:100%;height:auto}}section{{margin:50px 0;border-top:1px solid #ddd}}a{{color:#0072b2}}h1{{font-size:36px}}</style><h1>Recent model comparison</h1><p>{intro}</p><p>{links}</p>{body}</html>'
    (output / "index.html").write_text(document)
    return chosen_unet
