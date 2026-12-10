"""Small physical-statistics helpers shared by the AE/LIM/diffusion comparison."""

import numpy as np
import xarray as xr
from workflows.analysis.trajectory import complete_period


def matched_global_mean(field, reference, support):
    """Use the LIM's monthly reference-finite + training data-mask support.

    Reference values select available cells only; they never enter a generated
    state. Missing generated values on that support are errors, not extra masks.
    """
    xr.align(field, reference, support, join="exact", exclude={"member"})
    valid = np.isfinite(reference) & support
    if bool((valid & ~np.isfinite(field)).any()):
        raise ValueError(f"Nonfinite {field.name} on the comparison support")
    weights = np.cos(np.deg2rad(field.lat)).clip(min=0)
    result = field.where(valid).weighted(weights).mean(("lat", "lon"))
    if not bool(np.isfinite(result).all()):
        raise ValueError(f"Empty global-mean support for {field.name}")
    result.attrs["units"] = field.attrs.get("units", "")
    return result


def climate_maps(field, baseline, early, late):
    """Equal-month climatology and late-minus-early response, retaining members.

    Only cells finite throughout all three periods and all members survive.
    The caller additionally intersects this support across the compared sources.
    """
    field = field.reset_coords(drop=True)
    means = []
    # Eager accumulators are essential: a lazy zero would retain every block
    # in a growing Dask graph instead of releasing each year's physical fields.
    template = field.isel(time=0, drop=True).compute()
    support = xr.ones_like(template, dtype=bool)
    for period in (baseline, early, late):
        selected = complete_period(field, period)
        total = xr.zeros_like(support, dtype=np.float64)
        for first in range(0, selected.sizes["time"], 12):
            block = selected.isel(time=slice(first, first + 12)).compute()
            support &= np.isfinite(block).all("time")
            total += block.fillna(0).sum("time")
        means.append(total / selected.sizes["time"])
    if "member" in support.dims:
        support = support.all("member")
    result = xr.Dataset(
        dict(
            climatology=means[0].where(support),
            forced_change=(means[2] - means[1]).where(support),
            complete_support=support,
        )
    )
    result.attrs.update(
        units=field.attrs.get("units", ""),
        baseline=str(baseline),
        response=f"{late} minus {early}; equal months/years; members retained",
    )
    return result


def global_comparison_series(means, baseline):
    """Separate member axes prevent accidentally aligning unrelated members.

    Anomalies subtract each member's own baseline monthly global-mean cycle.
    Reference/AE may start before diffusion; missing coverage remains missing.
    """
    collected = {}
    variables = list(means["reference"].data_vars)
    for source, data in means.items():
        if set(data.data_vars) != set(variables):
            raise ValueError(f"Global-mean variables differ for {source}")
        for name in variables:
            values = data[name].reset_coords(drop=True)
            if "member" in values.dims:
                values = values.rename(member=f"{source}_member")
            scale = 86400 if name == "mtpr" else 1e-9 if name.startswith("ohc") else 1
            units = (
                "mm/day"
                if name == "mtpr"
                else (
                    "GJ/m²" if name.startswith("ohc") else values.attrs.get("units", "")
                )
            )
            values = values * scale
            monthly = (
                complete_period(values, baseline).groupby("time.month").mean("time")
            )
            anomaly = (values.groupby("time.month") - monthly).reset_coords(drop=True)
            for kind, field in (("mean", values), ("anomaly", anomaly)):
                field.attrs["units"] = units
                collected[f"{source}_{name}_{kind}"] = field
    combined = xr.Dataset(collected)
    combined.attrs.update(
        baseline=str(baseline),
        anomalies="Each trajectory's own baseline monthly global-mean cycle removed; trend retained",
        support="Reference-finite cells each month intersected with AE training data mask; may vary with time (e.g. D20)",
        interpretation="AE reconstructs the observed path; LIM/diffusion are independent stochastic realizations",
    )
    return combined


def plot_global_series(
    series, variables, labels, colors, output, *, baseline=(1966, 2006)
):
    """All-variable annual anomalies, plus nine-field raw/anomaly detail panels."""
    import matplotlib.pyplot as plt

    key = [
        name
        for name in (
            "t2m",
            "sst",
            "mtpr",
            "ohc300",
            "ohc700_minus_ohc300",
            "ssh",
            "mld",
            "sic",
            "d20",
        )
        if name in variables
    ]
    for names, columns, kind, monthly, filename in (
        (variables, 5, "anomaly", False, "global_anomalies_all"),
        (variables, 5, "mean", False, "global_means_all"),
        (key, 3, "anomaly", False, "global_anomalies"),
        (key, 3, "mean", False, "global_means"),
        (key, 3, "anomaly", True, "global_monthly_anomalies"),
    ):
        rows = (len(names) + columns - 1) // columns
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(4.5 * columns, 2.8 * rows),
            squeeze=False,
            layout="constrained",
        )
        for ax, name in zip(axes.flat, names):
            for source, label in labels.items():
                values = series[f"{source}_{name}_{kind}"].dropna("time", how="all")
                coordinate = "time"
                if not monthly:
                    # Exclude partial initial/final years, notably diffusion's 1850.
                    complete = values.time.groupby("time.year").count() == 12
                    values = (
                        values.groupby("time.year")
                        .mean("time")
                        .where(complete, drop=True)
                    )
                    coordinate = "year"
                member_dim = f"{source}_member"
                if member_dim in values.dims:
                    for member in values[member_dim]:
                        ax.plot(
                            values[coordinate],
                            values.sel({member_dim: member}),
                            color=colors[source],
                            alpha=0.22,
                            lw=0.5,
                        )
                    values = values.mean(member_dim)
                ax.plot(
                    values[coordinate],
                    values,
                    color=colors[source],
                    lw=0.7 if monthly else 1.1,
                    label=label,
                )
            if monthly:
                ax.axvspan(
                    np.datetime64(f"{baseline[0]}-01"),
                    np.datetime64(f"{baseline[1] + 1}-01"),
                    color="#e3b85c",
                    alpha=0.15,
                )
            else:
                ax.axvspan(*baseline, color="#e3b85c", alpha=0.15)
            if kind == "anomaly":
                ax.axhline(0, color=".4", lw=0.4)
            ax.set(title=name, ylabel=series[f"reference_{name}_{kind}"].attrs["units"])
            ax.grid(alpha=0.15)
        for ax in axes.flat[len(names) :]:
            ax.set_visible(False)
        axes[0, 0].legend(fontsize=8, frameon=False)
        subtitle = (
            f"Own {baseline[0]}–{baseline[1]} monthly baseline removed; trend retained"
            if kind == "anomaly"
            else "Physical global means"
        )
        fig.suptitle(
            f"{' / '.join(labels.values())}\n{subtitle}; thin lines = members, bold = ensemble mean"
        )
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{filename}.{extension}", dpi=180)
        plt.close(fig)
