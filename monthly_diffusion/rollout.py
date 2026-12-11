"""Monthly coupled latent iteration with exact same-device restart state."""

from contextlib import contextmanager
import random
import numpy as np
import pandas as pd
import torch
import xarray as xr


def rng_state(device):
    state = dict(
        torch=torch.get_rng_state(),
        numpy=np.random.get_state(),
        python=random.getstate(),
    )
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "mps" in state:
        torch.mps.set_rng_state(state["mps"].cpu())
    if "cuda" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


@contextmanager
def fixed_rng(seed, device):
    state = rng_state(device)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        restore_rng(state)


def month_features(time):
    angle = 2 * np.pi * (time.dt.month.values - 1) / 12
    return torch.tensor(
        np.stack((np.sin(angle), np.cos(angle)), -1), dtype=torch.float32
    )


def validate_months(time):
    serial = time.dt.year.values * 12 + time.dt.month.values
    if time.ndim != 1 or len(serial) == 0 or (np.diff(serial) != 1).any():
        raise ValueError("Time must contain unique, contiguous, increasing months")


def next_month(time):
    """Month-start valid time, retaining a cftime calendar when present."""
    if hasattr(time, "calendar"):
        year, month = time.year + (time.month == 12), time.month % 12 + 1
        return type(time)(year, month, 1)
    return (pd.Timestamp(time).to_period("M") + 1).to_timestamp().to_datetime64()


def co2_values(co2, time):
    """Scalar means constant; a trajectory must cover every requested month."""
    if np.isscalar(co2):
        values = np.full(len(time), float(co2))
    elif isinstance(co2, xr.DataArray) and co2.dims == ("time",):
        if co2.attrs.get("units", "ppm") not in ("ppm", "ppmv", "1e-6", "1.e-6"):
            raise ValueError(
                "CO2 must already be in ppm; no unit conversion is inferred"
            )
        # Match monthly labels, preserving the physical data's calendar.
        source = co2.time.dt.year.values * 12 + co2.time.dt.month.values
        target = time.dt.year.values * 12 + time.dt.month.values
        if len(np.unique(source)) != len(source):
            raise ValueError("CO2 contains duplicate months")
        lookup = dict(zip(source.tolist(), np.asarray(co2.values).tolist()))
        missing = [int(t) for t in target if int(t) not in lookup]
        if missing:
            raise ValueError(
                f"CO2 trajectory lacks {len(missing)} requested months; no extrapolation is performed"
            )
        values = np.array([lookup[int(t)] for t in target])
    else:
        raise TypeError("co2 must be a positive scalar or monthly xarray DataArray")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("CO2 must be finite positive ppm")
    return xr.DataArray(
        values, dims="time", coords={"time": time}, attrs={"units": "ppm"}
    )


def latent_templates(model):
    """Attach the model's mesh coordinates to latent outputs; no AE inference."""
    graph = model.geometry.meshes[-1]
    templates = []
    for component in ("atmosphere", "ocean"):
        # A scalar normalizer has one element even when the latent has many channels.
        channels = getattr(model.transition, f"{component}_latent_channels")
        templates.append(
            xr.DataArray(
                np.zeros((graph.n_nodes, channels), dtype="float32"),
                dims=("node", "channel"),
                coords=dict(
                    node=np.arange(graph.n_nodes),
                    channel=np.arange(channels),
                    node_lat=("node", graph.lat.cpu().numpy()),
                    node_lon=("node", graph.lon.cpu().numpy()),
                ),
                name=component,
                attrs=dict(coordinate_system="fixed_transition_normalized", units="1"),
            )
        )
    return templates


def calendar_features(time, calendar="monthly"):
    if calendar != "monthly":
        raise ValueError("Only monthly calendar conditioning is supported")
    return month_features(time)


@torch.no_grad()
def initialize_history(model, atmos, ocean, *, co2, members, seed):
    if (
        members < 1
        or atmos is None
        or ocean is None
        or min(atmos.sizes["time"], ocean.sizes["time"]) < 2
    ):
        raise ValueError(
            "Provide two adjacent physical history months and a positive member count"
        )
    model._validate_pair(atmos, ocean)
    validate_months(atmos.time)
    encoded = model.encode(
        atmos.isel(time=slice(-2, None)), ocean.isel(time=slice(-2, None)), co2=co2
    )
    history = [
        torch.tensor(z.values[::-1].copy(), device=model.device)
        .unsqueeze(0)
        .expand(members, -1, -1, -1)
        .clone()
        for z in encoded
    ]
    times = list(atmos.time.values[-2:][::-1])
    global_rng = rng_state(model.device)
    torch.manual_seed(seed)
    rng = rng_state(model.device)
    restore_rng(global_rng)
    return history, encoded, times, 0, rng


class Forecast:
    """Monthly latent iterator. Histories are newest first; noise is persistent AR(1)."""

    def __init__(
        self, model, atmos=None, ocean=None, *, co2, members=1, seed=0, state=None
    ):
        self.model, self.co2, self.members, self.seed = model, co2, members, seed
        self.templates = latent_templates(model)
        if state is not None:
            self.load_state_dict(state)
        else:
            self.history, _, self.times, _, self.rng = initialize_history(
                model, atmos, ocean, co2=co2, members=members, seed=seed
            )
            self.noise, self.step = (None, None), 0

    def __iter__(self):
        return self

    @torch.no_grad()
    def __next__(self):
        model = self.model
        time = next_month(self.times[0])
        time_array = xr.DataArray([time], dims="time", coords={"time": [time]})
        ppm = co2_values(self.co2, time_array)
        dates = xr.DataArray(
            self.times + [time], dims="time", coords={"time": self.times + [time]}
        )
        calendar = (
            month_features(dates)
            .reshape(1, 6)
            .expand(self.members, -1)
            .to(model.device)
        )
        ah = torch.cat((self.history[0][:, 0], self.history[0][:, 1]), -1)
        oh = torch.cat((self.history[1][:, 0], self.history[1][:, 1]), -1)
        external_rng = rng_state(model.device)
        restore_rng(self.rng)
        try:
            model.transition.eval()
            a, o, na, no = model.transition.sample(
                calendar, ah, oh, previous_noise=self.noise, co2=float(ppm.values[0])
            )
            self.rng = rng_state(model.device)
        finally:
            restore_rng(external_rng)
        self.noise = na, no
        self.history = [
            torch.stack((a, self.history[0][:, 0]), 1),
            torch.stack((o, self.history[1][:, 0]), 1),
        ]
        self.times, self.step = [time, self.times[0]], self.step + 1
        outputs = []
        for value, template in zip((a, o), self.templates):
            coords = {k: v for k, v in template.coords.items() if k != "time"}
            coords.update(time=[time], member=np.arange(self.members))
            outputs.append(
                xr.DataArray(
                    value.cpu().numpy()[None],
                    dims=("time", "member", "node", "channel"),
                    coords=coords,
                    name=template.name,
                    attrs=template.attrs,
                )
            )
        return tuple(outputs)

    def decode(self, atmosphere, ocean):
        fields = xr.merge(
            self.model.decode(atmosphere, ocean, co2=self.co2), compat="no_conflicts"
        )
        return fields.assign_coords(co2=co2_values(self.co2, fields.time))

    def state_dict(self):
        return dict(
            history=[v.detach().cpu().clone() for v in self.history],
            noise=[None if v is None else v.detach().cpu().clone() for v in self.noise],
            times=list(self.times),
            step=self.step,
            rng=self.rng,
        )

    def load_state_dict(self, state):
        if len(state["history"]) != 2 or len(state["noise"]) != 2 or state["step"] < 0:
            raise ValueError("Invalid forecast restart")
        dates = xr.DataArray(list(reversed(state["times"])), dims="time")
        if len(dates) != 2:
            raise ValueError("Restart requires both history dates")
        validate_months(dates)
        for h, n, t in zip(state["history"], state["noise"], self.templates):
            if h.shape != (self.members, 2, *t.shape) or not torch.isfinite(h).all():
                raise ValueError("Invalid restart latent histories")
            if state["step"] and (
                n is None
                or n.shape != (self.members, *t.shape)
                or not torch.isfinite(n).all()
            ):
                raise ValueError(
                    "Restart requires the last terminal noise of each component"
                )
        self.history = [v.to(self.model.device) for v in state["history"]]
        self.noise = tuple(
            None if v is None else v.to(self.model.device) for v in state["noise"]
        )
        self.times, self.step, self.rng = (
            list(state["times"]),
            state["step"],
            state["rng"],
        )
