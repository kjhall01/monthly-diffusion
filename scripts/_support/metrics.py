"""Accumulate epoch reports without retaining model graphs."""

import torch


class AEMetrics:
    def __init__(self, variables):
        self.count = 0
        self.loss = self.kl = self.mean_squared = self.posterior_variance = 0.0
        self.mse = torch.zeros(variables, dtype=torch.float64)
        self.physical = torch.zeros_like(self.mse)
        self.mean_mse = torch.zeros_like(self.mse)
        self.mean_physical = torch.zeros_like(self.mse)

    def add(
        self,
        count,
        loss,
        kl,
        mse,
        physical,
        *,
        mean_mse=None,
        mean_physical=None,
        mean=None,
        log_variance=None,
    ):
        self.count += count
        self.loss += count * float(loss.detach())
        self.kl += count * float(kl.detach())
        self.mse += count * mse.detach().cpu().double()
        self.physical += count * physical.detach().cpu().double()
        if mean_mse is not None:
            self.mean_mse += count * mean_mse.detach().cpu().double()
            self.mean_physical += count * mean_physical.detach().cpu().double()
            self.mean_squared += count * float(mean.detach().square().mean())
            self.posterior_variance += count * float(log_variance.detach().exp().mean())


def report_autoencoder(
    progress, train, val, variables, seconds, logger, beta, patience
):
    """Record normalized loss separately from physical RMSE, once per epoch."""
    row = dict(
        epoch=progress.epoch,
        optimizer_steps=progress.optimizer_steps,
        train_loss=train.loss / train.count,
        val_loss=val.loss / val.count,
        seconds=seconds,
        stale_epochs=progress.stale_epochs,
        beta=beta,
        train_kl_per_coordinate=train.kl / train.count,
        validation_kl_per_coordinate=val.kl / val.count,
        train_equal_variable_mse=float((train.mse / train.count).mean()),
        validation_equal_variable_mse=float((val.mse / val.count).mean()),
        validation_mean_reconstruction_mse=float((val.mean_mse / val.count).mean()),
        validation_posterior_mean_squared=val.mean_squared / val.count,
        validation_posterior_variance=val.posterior_variance / val.count,
    )
    logger.info(
        "Epoch %04d | train %.6f validation %.6f | %.1f s/epoch | stale %d/%d",
        progress.epoch,
        row["train_loss"],
        row["val_loss"],
        seconds,
        progress.stale_epochs,
        patience,
    )
    logger.info(
        "  sampled reconstruction %.6f | KL/coordinate %.6g | posterior-mean reconstruction %.6f",
        row["validation_equal_variable_mse"],
        row["validation_kl_per_coordinate"],
        row["validation_mean_reconstruction_mse"],
    )
    for index, variable in enumerate(variables):
        for prefix, metrics in (("train", train), ("val", val)):
            row[f"{prefix}_rmse_{variable.name}"] = float(
                (metrics.physical[index] / metrics.count).sqrt()
            )
            row[f"{prefix}_normalized_rmse_{variable.name}"] = float(
                (metrics.mse[index] / metrics.count).sqrt()
            )
        row[f"val_mean_rmse_{variable.name}"] = float(
            (val.mean_physical[index] / val.count).sqrt()
        )
        logger.info(
            "  %s [%s] | physical RMSE train %.6g validation %.6g | posterior-mean validation %.6g",
            variable.name,
            variable.units,
            row[f"train_rmse_{variable.name}"],
            row[f"val_rmse_{variable.name}"],
            row[f"val_mean_rmse_{variable.name}"],
        )
    progress.history.append(row)
