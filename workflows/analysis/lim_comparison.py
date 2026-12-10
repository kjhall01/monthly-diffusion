"""Global trajectories and streaming lagged ENSO maps for latent LIM experiments."""

from pathlib import Path
import numpy as np
import xarray as xr


def lagged_enso_maps(
    field, index, lags, block_months=12, *, remove_seasonal_trend=True
):
    """Partial regressions per +1°C Niño3.4; positive lag means field follows index.

    Remove twelve monthly intercepts and a linear trend separately for every
    trajectory, on the exact paired months for each lag. Accumulate sufficient
    statistics in small time blocks. Only cells finite in every paired month
    and member are retained. Caller intersects support across compared sources.
    For supplied ensemble-mean anomalies, set remove_seasonal_trend=False: fit
    only a per-member intercept, preserving seasonal and long-period variability.
    """
    if "member" not in field.dims:
        field = field.expand_dims(member=[0])
    if "member" not in index.dims:
        index = index.expand_dims(member=[0])
    field = field.transpose("member", "time", "lat", "lon")
    index = index.transpose("member", "time")
    xr.align(field, index, join="exact")
    if not np.isfinite(index).all():
        raise ValueError("Niño3.4 index must be finite")
    keys = field.time.dt.year.values * 12 + field.time.dt.month.values
    if np.any(np.diff(keys) != 1) or len(keys) < 36:
        raise ValueError("Need at least 36 consecutive months")
    members, months, nlat, nlon = field.shape
    cells = nlat * nlon
    design = (
        np.column_stack(
            (
                np.eye(12)[field.time.dt.month.values - 1],
                (keys - keys.mean()) / 12,
            )
        )
        if remove_seasonal_trend
        else np.ones((months, 1))
    )
    terms = design.shape[1]
    predictors, inverses, selections = [], [], []
    for lag in lags:
        positions = np.arange(max(0, lag), min(months, months + lag))
        x = index.values[:, positions - lag].astype(np.float64)
        nuisance = design[positions]
        if np.linalg.matrix_rank(nuisance) != terms:
            raise ValueError("Insufficient paired months for requested lag")
        residual = x - (nuisance @ np.linalg.lstsq(nuisance, x.T, rcond=None)[0]).T
        padded = np.zeros((members, months))
        padded[:, positions] = residual
        predictors.append(padded)
        inverses.append(np.linalg.inv(nuisance.T @ nuisance))
        selections.append(positions)
    count = np.zeros((len(lags), members, cells), dtype=np.int32)
    cross = np.zeros_like(count, dtype=np.float64)
    square = np.zeros_like(cross)
    nuisance_cross = np.zeros((len(lags), members, terms, cells))
    for first in range(0, months, block_months):
        positions = np.arange(first, min(first + block_months, months))
        values = np.asarray(field.isel(time=positions).compute(), dtype=np.float64)
        values = values.reshape(members, len(positions), cells)
        finite = np.isfinite(values)
        values = np.where(finite, values, 0)
        for k, selected in enumerate(selections):
            keep = np.isin(positions, selected)
            p, y = positions[keep], values[:, keep]
            count[k] += finite[:, keep].sum(1)
            square[k] += (y * y).sum(1)
            cross[k] += np.einsum("mt,mtk->mk", predictors[k][:, p], y)
            nuisance_cross[k] += np.einsum("td,mtk->mdk", design[p], y)
    index_square = np.stack([(x * x).sum(1) for x in predictors])
    nuisance_square = np.stack(
        [
            np.einsum("mdk,de,mek->mk", sums, inverse, sums, optimize=True)
            for sums, inverse in zip(nuisance_cross, inverses)
        ]
    )
    residual_square = (square - nuisance_square).clip(min=0)
    complete = np.stack(
        [(count[k] == len(selected)).all(0) for k, selected in enumerate(selections)]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        member_slope = cross / index_square[..., None]
        slope = cross.sum(1) / index_square.sum(1)[:, None]
        correlation = cross.sum(1) / np.sqrt(
            index_square.sum(1)[:, None] * residual_square.sum(1)
        )
    slope = np.where(complete, slope, np.nan)
    correlation = np.where(complete, correlation, np.nan)
    member_slope = np.where(complete[:, None], member_slope, np.nan)
    result = xr.Dataset(
        dict(
            slope=(("lag", "lat", "lon"), slope.reshape(len(lags), nlat, nlon)),
            correlation=(
                ("lag", "lat", "lon"),
                correlation.reshape(len(lags), nlat, nlon),
            ),
            member_slope=(
                ("lag", "member", "lat", "lon"),
                member_slope.reshape(len(lags), members, nlat, nlon),
            ),
            sample_count=(
                ("lag", "member", "lat", "lon"),
                count.reshape(len(lags), members, nlat, nlon),
            ),
            complete_support=(
                ("lag", "lat", "lon"),
                complete.reshape(len(lags), nlat, nlon),
            ),
            paired_months=("lag", [len(p) for p in selections]),
        ),
        coords=dict(lag=lags, member=field.member, lat=field.lat, lon=field.lon),
        attrs=dict(
            lag_definition="Positive lag: field at t+lag regressed on its own Niño3.4 at t",
            nuisance=(
                "Per-member joint monthly-intercept and linear-trend removal on exact lag-paired months"
                if remove_seasonal_trend
                else "Per-member intercept only on exact lag-paired months; supplied ensemble anomalies, no seasonal or trend fit"
            ),
            pooling="Pool cross-products over member and time; never regress ensemble-mean fields",
            support="Every paired month and member must be finite; no fill of missing physical values",
            period=f"{str(field.time.values[0])[:7]} to {str(field.time.values[-1])[:7]}",
        ),
    )
    result.slope.attrs["units"] = field.attrs.get("units", "") + " per degC Niño3.4"
    result.correlation.attrs["units"] = "1"
    return result


def plot_teleconnection_panels(
    rows, columns, fields, units, path, title, shared_scale=False, symmetric=True
):
    """Robinson maps with common scales; nonsymmetric scales suit climatologies."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from cartopy.util import add_cyclic_point

    fig, axes = plt.subplots(
        len(rows),
        len(columns),
        figsize=(4.1 * len(columns), 2.65 * len(rows)),
        subplot_kw=dict(projection=ccrs.Robinson(central_longitude=180)),
        squeeze=False,
        layout="constrained",
    )
    display = []
    if shared_scale:
        all_values = np.concatenate(
            [np.asarray(f)[np.isfinite(f)] for row in fields for f in row]
        )
        shared_limit = max(float(np.percentile(np.abs(all_values), 99)), 1e-12)
    for r, row in enumerate(rows):
        finite = np.concatenate([np.asarray(f)[np.isfinite(f)] for f in fields[r]])
        limit = (
            shared_limit
            if shared_scale
            else max(float(np.percentile(np.abs(finite), 99)), 1e-12)
        )
        vmin, vmax = -limit, limit
        if not symmetric:
            vmin, vmax = np.percentile(all_values if shared_scale else finite, [1, 99])
            if vmin == vmax:
                vmin, vmax = vmin - 1e-12, vmax + 1e-12
        for c, (ax, field) in enumerate(zip(axes[r], fields[r])):
            values, longitude = add_cyclic_point(field.values, coord=field.lon)
            mesh = ax.pcolormesh(
                longitude,
                field.lat,
                values,
                transform=ccrs.PlateCarree(),
                cmap="RdBu_r" if symmetric else "viridis",
                vmin=vmin,
                vmax=vmax,
                rasterized=True,
            )
            ax.coastlines(resolution="110m", linewidth=0.45)
            ax.set_global()
            ax.set_title(f"{row} · {columns[c]}", fontsize=10)
        fig.colorbar(
            mesh,
            ax=axes[r].tolist(),
            orientation="horizontal",
            shrink=0.75,
            pad=0.03,
            aspect=65,
            extend="both",
            label=units[r],
        )
        display.append(
            dict(
                row=row,
                limit=limit,
                vmin=float(vmin),
                vmax=float(vmax),
                display_percentile=99,
            )
        )
    fig.suptitle(title, fontsize=13)
    for suffix in (".png", ".pdf"):
        fig.savefig(Path(path).with_suffix(suffix), dpi=170, bbox_inches="tight")
    plt.close(fig)
    return display


def plot_global_comparison(run, output, model_label="Stochastic linear rollout"):
    """Overlay all monthly global anomalies and annual means; retain every member."""
    import matplotlib.pyplot as plt
    from workflows.analysis.long_rollout import save_dataset

    with xr.open_dataset(output / "global_means.nc") as data:
        generated = data.load()
    variables = list(generated.data_vars)
    collected = {}
    for name in variables:
        with xr.open_dataset(run / "analysis/ae" / f"{name}_series.nc") as data:
            reference = data.reference_global_mean.sel(time=generated.time).load()
            ae = data.generated_global_mean.sel(time=generated.time).load()
        scale = 86400 if name == "mtpr" else 1e-9 if name.startswith("ohc") else 1
        units = (
            "mm/day"
            if name == "mtpr"
            else (
                "GJ/m²"
                if name.startswith("ohc")
                else generated[name].attrs.get("units", "")
            )
        )
        for label, values in (
            ("reference", reference),
            ("ae", ae),
            ("lim", generated[name]),
        ):
            values = values * scale
            monthly = (
                values.sel(time=slice("1966", "2006"))
                .groupby("time.month")
                .mean("time")
            )
            anomaly = (values.groupby("time.month") - monthly).reset_coords(drop=True)
            for kind, field in (("mean", values), ("anomaly", anomaly)):
                field.attrs["units"] = units
                collected[f"{name}_{label}_{kind}"] = field
    combined = xr.Dataset(collected)
    combined.attrs["anomalies"] = (
        "Own 1966–2006 monthly climatology of each global-mean series removed; no detrending"
    )
    save_dataset(combined, output / "global_mean_comparison.nc")
    key = [
        "t2m",
        "sst",
        "mtpr",
        "ohc300",
        "ohc700_minus_ohc300",
        "ssh",
        "mld",
        "sic",
        "d20",
    ]
    for names, shape, filename, monthly in (
        (variables, (5, 5), "global_mean_anomalies_all", False),
        (key, (3, 3), "global_mean_anomalies", False),
        (key, (3, 3), "global_mean_monthly_anomalies", True),
    ):
        fig, axes = plt.subplots(
            *shape, figsize=(4.4 * shape[1], 2.8 * shape[0]), layout="constrained"
        )
        for ax, name in zip(axes.flat, names):
            for source, label, color in (
                ("reference", "Reference", "black"),
                ("ae", "AE reconstruction", "#0072b2"),
                ("lim", model_label, "#d55e00"),
            ):
                values = combined[f"{name}_{source}_anomaly"]
                if not monthly:
                    values = values.groupby("time.year").mean("time")
                coordinate = "time" if monthly else "year"
                if "member" in values.dims:
                    for member in values.member.values:
                        ax.plot(
                            values[coordinate],
                            values.sel(member=member),
                            color=color,
                            alpha=0.18,
                            lw=0.5,
                        )
                    values = values.mean("member")
                ax.plot(
                    values[coordinate],
                    values,
                    color=color,
                    lw=0.65 if monthly else 1.1,
                    label=label,
                )
            if monthly:
                ax.axvspan(
                    np.datetime64("1966-01"),
                    np.datetime64("2007-01"),
                    color="#e3b85c",
                    alpha=0.15,
                )
            else:
                ax.axvspan(1966, 2006, color="#e3b85c", alpha=0.15)
            ax.axhline(0, color=".4", lw=0.4)
            ax.set(title=name, ylabel=combined[f"{name}_ae_anomaly"].attrs["units"])
            ax.grid(alpha=0.15)
        axes[0, 0].legend(fontsize=8, frameon=False)
        fig.suptitle(
            f"1850–2100 · reference, AE reconstruction, {model_label}\n"
            "Own 1966–2006 monthly baseline removed; January 1850 is initialization; thin orange = members"
        )
        for suffix in (".png", ".pdf"):
            fig.savefig(output / (filename + suffix), dpi=180)
        plt.close(fig)
