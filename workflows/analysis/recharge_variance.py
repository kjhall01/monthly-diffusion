"""Physical recharge-cycle diagnostics and variance by timescale.

Inputs are already ensemble-mean anomalies. Members remain separate for all
temporal calculations. No learned transition is fitted or used for prediction.
"""

from pathlib import Path
import numpy as np
import xarray as xr
from scipy import signal
from scipy.stats import binned_statistic_2d

BANDS = ["2-6_months", "6-24_months", "2-7_years", "over_7_years"]
BAND_LABELS = ["2–6 months", "6–24 months", "2–7 years", ">7 years"]


def check_months(field):
    keys = field.time.dt.year.values * 12 + field.time.dt.month.values
    if np.any(np.diff(keys) != 1):
        raise ValueError("Temporal diagnostics require consecutive monthly samples")


def fixed_area_mean(field, area, support, lat_bounds, lon_bounds):
    """Regional mean with fixed native-support area weights, including wet fractions."""
    field, area, support = xr.align(field, area, support, join="exact")
    keep = (
        support
        & (area.lat >= lat_bounds[0])
        & (area.lat <= lat_bounds[1])
        & (area.lon >= lon_bounds[0])
        & (area.lon < lon_bounds[1])
    )
    weights = area.where(keep, 0)
    if float(weights.sum()) <= 0:
        raise ValueError("Empty regional support")
    if bool((keep & ~np.isfinite(field)).any()):
        raise ValueError("Missing field on fixed regional support")
    return (field.fillna(0) * weights).sum(("lat", "lon")) / weights.sum()


def band_variance(field, support, segment_months=240):
    """Integrate one-sided memberwise Welch PSD over disjoint frequency bands.

    Frequencies are cycles/year. Hann windows, 50% overlap, segment-mean removal,
    and no linear detrending match the existing ENSO spectra. Sum PSD bins times
    df (not trapezoids across disconnected bands). All bands sum to the total
    Welch power, a windowed variance estimate, not exactly the full-record variance.
    Missing cells are excluded, never time-interpolated.
    """
    check_months(field)
    field = field.transpose("member", "time", "lat", "lon")
    values = field.values.astype(float).reshape(
        field.sizes["member"], field.sizes["time"], -1
    )
    cells = np.flatnonzero(support.values.ravel())
    values = values[:, :, cells]
    if not np.isfinite(values).all():
        raise ValueError("Missing spectral input on fixed support")
    frequency, psd = signal.welch(
        values,
        fs=12,
        window="hann",
        nperseg=segment_months,
        noverlap=segment_months // 2,
        detrend="constant",
        scaling="density",
        axis=1,
    )
    df = frequency[1] - frequency[0]
    selections = [
        frequency > 2,
        (frequency > 0.5) & (frequency <= 2),
        (frequency >= 1 / 7) & (frequency <= 0.5),
        frequency < 1 / 7,
    ]
    if not np.all(np.stack(selections).sum(0) == 1):
        raise AssertionError("Frequency bands must partition all bins")
    power = np.stack([psd[:, keep].sum(1) * df for keep in selections], axis=1)
    total = psd.sum(1) * df
    np.testing.assert_allclose(power.sum(1), total, rtol=1e-12, atol=1e-14)
    shape = (field.sizes["member"], len(BANDS), field.sizes["lat"], field.sizes["lon"])
    result = np.full((shape[0], shape[1], support.size), np.nan)
    result[:, :, cells] = power
    full_variance = np.full((shape[0], support.size), np.nan)
    full_variance[:, cells] = np.var(values, axis=1)
    dataset = xr.Dataset(
        dict(
            variance=(("member", "band", "lat", "lon"), result.reshape(shape)),
            record_variance=(
                ("member", "lat", "lon"),
                full_variance.reshape(shape[0], shape[2], shape[3]),
            ),
            support=support,
        ),
        coords=dict(member=field.member, band=BANDS, lat=field.lat, lon=field.lon),
    )
    dataset["welch_total"] = dataset.variance.sum("band", skipna=False)
    dataset.attrs.update(
        method="Memberwise Welch; Hann; 240-month segments; 50% overlap; segment mean removed; no linear trend or seasonal fit",
        frequency_bins="fast f>2; annual .5<f<=2; interannual 1/7<=f<=.5; slow f<1/7 (cycles/year); monthly Nyquist 6",
        units=f"({field.attrs.get('units', '')})^2",
    )
    return dataset


def lag_relationship(driver, response, lags=range(-24, 25), season=None):
    """Corr(driver[t], response[t+lag]); positive lag means driver leads.

    Subtract the paired sample mean separately for each member. Seasons select
    driver dates, so a seasonal curve never mixes lead/lag calendar definitions.
    These are associations, not causal feedback estimates.
    """
    driver, response = xr.align(driver, response, join="exact")
    check_months(driver)
    x, y = (
        driver.transpose("member", "time").values,
        response.transpose("member", "time").values,
    )
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Lag indices must be finite")
    lags = list(lags)
    corr, slope, count = [], [], []
    seasons = np.asarray(driver.time.dt.season)
    for lag in lags:
        take = np.arange(max(0, -lag), min(x.shape[1], x.shape[1] - lag))
        if season is not None:
            take = take[seasons[take] == season]
        a, b = x[:, take], y[:, take + lag]
        a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        xx, yy, xy = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
        corr.append(xy / np.sqrt(xx * yy))
        slope.append(xy / xx)
        count.append(len(take))
    return xr.Dataset(
        dict(
            correlation=(("member", "lag"), np.stack(corr, axis=1)),
            slope=(("member", "lag"), np.stack(slope, axis=1)),
            paired_months=("lag", count),
        ),
        coords=dict(member=driver.member, lag=lags),
        attrs=dict(
            lag_definition="positive lag: driver leads response",
            season="all" if season is None else season,
        ),
    )


def phase_flow(temperature, heat, temperature_scale, heat_scale, edges, min_count=8):
    """Observed monthly displacements in a common, reference-scaled phase plane.

    Center each member over the selected period for covariance geometry only.
    Never divide by a model's own SD. No transitions cross member boundaries.
    Counts are monthly pairs, not independent samples or uncertainty estimates.
    """
    temperature, heat = xr.align(temperature, heat, join="exact")
    check_months(temperature)
    t = temperature.transpose("member", "time").values.astype(float)
    h = heat.transpose("member", "time").values.astype(float)
    t = (t - t.mean(1, keepdims=True)) / temperature_scale
    h = (h - h.mean(1, keepdims=True)) / heat_scale
    x, y = t[:, :-1].ravel(), h[:, :-1].ravel()
    dx, dy = np.diff(t, axis=1).ravel(), np.diff(h, axis=1).ravel()
    count = np.histogram2d(x, y, bins=(edges, edges))[0]
    u = binned_statistic_2d(x, y, dx, statistic="mean", bins=(edges, edges)).statistic
    v = binned_statistic_2d(x, y, dy, statistic="mean", bins=(edges, edges)).statistic
    centers = 0.5 * (np.asarray(edges[:-1]) + np.asarray(edges[1:]))
    # Signed rotation about the origin: negative is clockwise (heat leads SST).
    cross = t[:, :-1] * h[:, 1:] - h[:, :-1] * t[:, 1:]
    radius2 = t[:, :-1] ** 2 + h[:, :-1] ** 2
    rotation = cross.mean(1) / radius2.mean(1)
    return xr.Dataset(
        dict(
            count=(("temperature_bin", "heat_bin"), count),
            d_temperature=(
                ("temperature_bin", "heat_bin"),
                np.where(count >= min_count, u, np.nan),
            ),
            d_heat=(
                ("temperature_bin", "heat_bin"),
                np.where(count >= min_count, v, np.nan),
            ),
            rotation=("member", rotation),
            covariance=(
                ("axis", "axis_other"),
                np.cov(np.stack((t.ravel(), h.ravel())), ddof=0),
            ),
        ),
        coords=dict(
            temperature_bin=centers,
            heat_bin=centers,
            member=temperature.member,
            axis=["T", "H"],
            axis_other=["T", "H"],
        ),
        attrs=dict(
            temperature_scale=temperature_scale,
            heat_scale=heat_scale,
            minimum_bin_count=min_count,
            centering="Per-member period mean removed for phase geometry only; no seasonal or trend removal",
            rotation="Mean T[t]*H[t+1]-H[t]*T[t+1], divided by mean radius squared; negative clockwise; descriptive, not a fitted eigenfrequency",
        ),
    )


def save_figure(fig, path):
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + extension), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_phase_planes(flows, labels, path, heat_label, period):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    fig, axes = plt.subplots(
        1,
        len(labels),
        figsize=(17, 5.3),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    for ax, (source, label) in zip(axes, labels.items()):
        ds = flows[source]
        x, y = np.meshgrid(ds.temperature_bin, ds.heat_bin, indexing="ij")
        occupancy = ds["count"] / ds["count"].sum()
        ax.contourf(
            x,
            y,
            occupancy,
            levels=[0, 0.01, 0.025, 0.05, 0.1, 0.2, 1],
            cmap="Blues",
            alpha=0.65,
        )
        ax.quiver(
            x,
            y,
            3 * ds.d_temperature,
            3 * ds.d_heat,
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.006,
            color="#a52c24",
        )
        eigenvalues, vectors = np.linalg.eigh(ds.covariance)
        angle = np.rad2deg(np.arctan2(vectors[1, -1], vectors[0, -1]))
        ax.add_patch(
            Ellipse(
                (0, 0),
                2 * np.sqrt(eigenvalues[-1]),
                2 * np.sqrt(eigenvalues[0]),
                angle=angle,
                fill=False,
                color=".2",
                lw=1.2,
            )
        )
        ax.axhline(0, lw=0.5, color=".6")
        ax.axvline(0, lw=0.5, color=".6")
        ax.set(
            title=label,
            xlabel="Niño3.4 / historical reference SD",
            aspect="equal",
            xlim=(-3.6, 3.6),
            ylim=(-3.6, 3.6),
        )
    axes[0].set_ylabel(f"{heat_label} / historical reference SD")
    fig.suptitle(
        f"Recharge–discharge phase plane | {period}\nArrows: 3 × mean one-month displacement; ≥8 paired months/bin. Ellipse: 1 SD covariance.\nMember means removed for geometry; every source uses the same historical-reference scales.",
        fontsize=11,
    )
    save_figure(fig, path)


def plot_lag_relationships(
    relationships, pairs, labels, colors, path, period, seasonal=False
):
    import matplotlib.pyplot as plt

    panels = ["DJF", "MAM", "JJA", "SON"] if seasonal else list(pairs)
    fig, axes = plt.subplots(
        2,
        2 if seasonal else 3,
        figsize=(13 if seasonal else 17, 8),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    for ax, panel in zip(axes.flat, panels):
        key = ("heat_to_sst", panel) if seasonal else (panel, "all")
        for source, label in labels.items():
            ds = relationships[source, *key]
            y = ds.correlation
            ax.plot(ds.lag, y.mean("member"), color=colors[source], label=label, lw=1.8)
            if y.sizes["member"] > 1:
                lo, hi = y.quantile([0.1, 0.9], "member").values
                ax.fill_between(ds.lag, lo, hi, color=colors[source], alpha=0.1)
        ax.axhline(0, color=".5", lw=0.6)
        ax.axvline(0, color=".5", lw=0.6)
        title = (
            f"OHC300 → Niño3.4 | driver months {panel}" if seasonal else pairs[panel][2]
        )
        ax.set(
            title=title,
            xlabel="Lag (months): positive = driver leads",
            ylabel="Member correlation",
            ylim=(-1, 1),
            xlim=(-24, 24),
            xticks=range(-24, 25, 6),
        )
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(
        f"Recharge, winds and thermocline relationships | {period}\nEnsemble mean removed; no seasonal/trend fit; shading is member range, not a confidence interval",
        fontsize=12,
    )
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    save_figure(fig, path)


def plot_variance_ratios(rows, columns, fields, path, title):
    """Fixed log2 ratio scale, so 0.25/0.5/1/2/4 mean variance ratios."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from cartopy.util import add_cyclic_point

    fig, axes = plt.subplots(
        len(rows),
        len(columns),
        figsize=(4.5 * len(columns), 2.6 * len(rows)),
        subplot_kw=dict(projection=ccrs.Robinson(central_longitude=180)),
        squeeze=False,
        layout="constrained",
    )
    for i, row in enumerate(rows):
        for j, column in enumerate(columns):
            field = fields[i][j]
            values, lon = add_cyclic_point(np.log2(field), coord=field.lon)
            ax = axes[i, j]
            mesh = ax.pcolormesh(
                lon,
                field.lat,
                values,
                transform=ccrs.PlateCarree(),
                cmap="RdBu_r",
                vmin=-3,
                vmax=3,
                rasterized=True,
            )
            ax.coastlines(resolution="110m", linewidth=0.45)
            ax.set_global()
            ax.set_title(f"{row} | {column}", fontsize=10)
    bar = fig.colorbar(
        mesh,
        ax=axes.ravel().tolist(),
        orientation="horizontal",
        shrink=0.75,
        aspect=60,
        extend="both",
        label="Variance ratio (not SD ratio)",
    )
    bar.set_ticks(range(-3, 4), labels=["⅛", "¼", "½", "1", "2", "4", "8"])
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
