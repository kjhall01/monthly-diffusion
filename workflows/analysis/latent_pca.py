"""Comparable first-three-PC views of observed monthly latent states."""

import calendar
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd
import torch

from monthly_diffusion.checkpoints import (
    file_digest,
    load_latents,
    load_checkpoint,
    atomic_save,
)


def compare_latent_pca(
    runs,
    labels,
    output,
    *,
    remove_monthly=False,
    note="",
    components=("atmosphere", "ocean"),
):
    """Use raw encoder units, retaining or removing training-only monthly means.

    Each component/AE gets its own PCA basis; directions cannot be compared
    directly across models. Save points, bases, variance shares and identities.
    """
    output = Path(output)
    if not components or not set(components).issubset({"atmosphere", "ocean"}):
        raise ValueError("Choose atmosphere and/or ocean")
    output.mkdir(parents=True, exist_ok=True)
    stem = "latent_pca_month_removed" if remove_monthly else "latent_pca_month"
    colors = plt.colormaps["twilight_shifted"](np.arange(12) / 12)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(0.5, 13.5), 12)
    single_row = len(components) == 1
    fig = plt.figure(figsize=(22.5, 7.5 if single_row else 11.5), facecolor="white")
    fig.subplots_adjust(
        left=0.035,
        right=0.94,
        bottom=0.16 if single_row else 0.105,
        top=0.83 if single_row else 0.88,
        wspace=0.13,
        hspace=0.18,
    )
    fig.suptitle(
        (
            "Latent PCA after monthly mean removal"
            if remove_monthly
            else "Latent seasonal geometry: first three principal components"
        ),
        fontsize=21,
        y=0.99 if single_row else 0.97,
    )
    fig.text(
        0.5,
        0.925,
        (
            "1966–2006 · one point per month · raw encoder units · "
            + (
                "training monthly means removed; PCA refitted"
                if remove_monthly
                else "seasonal cycle retained"
            )
        ),
        ha="center",
        va="top" if single_row else "baseline",
        fontsize=12,
    )

    scores, summaries, identities, bases = [], [], {}, {}
    matched_dates = None
    for row, component in enumerate(components):
        for column, (name, run) in enumerate(runs.items()):
            cache = load_latents(run, component)
            dates = pd.DatetimeIndex(cache["training_time"].values)
            if matched_dates is None:
                matched_dates = dates
                assert dates.to_period("M").equals(
                    pd.period_range("1966-01", "2006-12", freq="M")
                )
            else:
                np.testing.assert_array_equal(dates, matched_dates)
            months = torch.tensor(dates.month.to_numpy())
            raw = cache["normalizer"].denormalize(
                cache["training"].double(), months=months
            )
            torch.testing.assert_close(
                cache["normalizer"].normalize(raw, months=months),
                cache["training"].double(),
            )
            x = raw.flatten(1)
            x = x - x.mean(0)
            assert bool(torch.isfinite(x).all())
            # Seasonal share across ALL latent coordinates, not just the plotted PCs.
            # The remaining variance can include trends as well as internal variability.
            monthly_mean = torch.stack(
                [x[months == month].mean(0) for month in range(1, 13)]
            )
            seasonal = monthly_mean[months - 1]
            seasonal_fraction = float(seasonal.square().sum() / x.square().sum())
            residual_fraction = float((x - seasonal).square().sum() / x.square().sum())
            np.testing.assert_allclose(seasonal_fraction + residual_fraction, 1.0)
            if remove_monthly:
                x = x - seasonal
                for month in range(1, 13):
                    torch.testing.assert_close(
                        x[months == month].mean(0),
                        torch.zeros_like(x[0]),
                        atol=1e-10,
                        rtol=0,
                    )
            u, singular, vh = torch.linalg.svd(x, full_matrices=False)
            variance = singular.square() / singular.square().sum()
            # Fix arbitrary PCA signs for reproducible plotting; axes are not shared
            # between different AEs, even when both axes are called PC1, PC2 or PC3.
            signs = torch.sign(
                vh[:3, :].gather(1, vh[:3, :].abs().argmax(1)[:, None])
            ).ravel()
            pcs = u[:, :3] * singular[:3] * signs
            torch.testing.assert_close(pcs, x @ (vh[:3] * signs[:, None]).T)
            bases[f"{name}/{component}"] = dict(
                basis=vh[:3] * signs[:, None],
                temporal_center=raw.flatten(1).mean(0),
                monthly_departures=monthly_mean,
                remove_monthly=remove_monthly,
                explained_fractions=variance,
            )
            points = pcs.numpy()
            fractions = variance[:3].numpy()

            ax = fig.add_subplot(
                len(components),
                len(runs),
                row * len(runs) + column + 1,
                projection="3d",
            )
            scatter = ax.scatter(
                *points.T,
                c=dates.month,
                cmap=cmap,
                norm=norm,
                s=15,
                alpha=0.8,
                depthshade=False,
                linewidths=0,
            )
            ax.view_init(elev=23, azim=-58)
            ax.set_box_aspect((1, 1, 1))
            # Equal numerical ranges on the three axes preserve PCA geometry.
            half_range = np.ptp(points, axis=0).max() * 0.55
            middle = (points.max(0) + points.min(0)) / 2
            for setter, center in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), middle):
                setter(center - half_range, center + half_range)
            for setter, k in zip(
                (ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), range(3)
            ):
                setter(f"PC{k + 1} ({100 * fractions[k]:.1f}%)", labelpad=7)
            ax.tick_params(labelsize=8, pad=0)
            ax.set_title(
                f"{labels[name]}\n{component.capitalize()} · first 3 PCs: {100 * fractions.sum():.1f}%",
                fontsize=12,
                pad=8,
            )
            for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                pane.set_facecolor((0.96, 0.97, 0.98, 1))

            scores.append(
                pd.DataFrame(
                    dict(
                        model=name,
                        component=component,
                        time=dates,
                        month=dates.month,
                        pc1=points[:, 0],
                        pc2=points[:, 1],
                        pc3=points[:, 2],
                    )
                )
            )
            summaries.append(
                dict(
                    model=name,
                    component=component,
                    selected_epoch=load_checkpoint(run / component / "model.pt")[
                        "epoch"
                    ],
                    monthly_mean_removed=remove_monthly,
                    samples=len(dates),
                    pc1_fraction=float(fractions[0]),
                    pc2_fraction=float(fractions[1]),
                    pc3_fraction=float(fractions[2]),
                    first_three_fraction=float(fractions.sum()),
                    seasonal_fraction_all_coordinates=seasonal_fraction,
                    residual_fraction_all_coordinates=residual_fraction,
                )
            )
            identities[f"{name}/{component}"] = dict(
                run=str(run),
                model_digest=cache["model_digest"],
                setup_digest=cache["setup_digest"],
                latent_cache_digest=file_digest(run / component / "latents.pt"),
            )
            print(
                name,
                component,
                "first three PCs:",
                np.round(fractions * 100, 2),
                f"; monthly climatology: {seasonal_fraction:.1%} of all temporal variance",
                flush=True,
            )

    colorbar = fig.colorbar(
        scatter, cax=fig.add_axes((0.956, 0.27, 0.012, 0.43)), ticks=range(1, 13)
    )
    colorbar.ax.set_yticklabels(calendar.month_abbr[1:])
    colorbar.set_label("Month of year", labelpad=9)
    fig.text(
        0.5,
        0.07 if single_row else 0.047,
        (
            "PCA fitted independently; axes use each AE's own latent units. Percentages describe "
            + (
                "remaining variance; monthly means coincide by construction."
                if remove_monthly
                else "total temporal variance, with the seasonal cycle retained."
            )
        ),
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.035 if single_row else 0.025,
        note,
        ha="center",
        fontsize=11,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(
            output / f"{stem}.{suffix}",
            dpi=190,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.15,
        )
    plt.close(fig)
    pd.concat(scores, ignore_index=True).to_csv(output / "pca_scores.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "explained_variance.csv", index=False)
    (output / "identity.json").write_text(
        json.dumps(
            dict(
                inputs=identities,
                period=["1966-01", "2006-12"],
                method="Raw encoder outputs; independent PCA by AE/component; temporal mean removed; no whitening, detrending or feature standardization",
                monthly_mean_removed=remove_monthly,
                comparison_note=note,
                script_sha256=file_digest(Path(__file__)),
            ),
            indent=2,
        )
        + "\n"
    )
    atomic_save(bases, output / "pca_bases.pt")
    print(output / f"{stem}.png", flush=True)
