"""Fixed transfer amplitude/masks, learned corrections, and the raw signal path."""

from types import SimpleNamespace

import pytest
import torch

from monthly_diffusion.autoencoder import Autoencoder, FixedTransfer
from monthly_diffusion.checkpoints import autoencoder_parameters
from monthly_diffusion.loading import build_autoencoder
from monthly_diffusion.mesh import build_mesh_hierarchy


@pytest.fixture
def geometry():
    return build_mesh_hierarchy(nlat=18, nlon=36, mesh_levels=(1, 0))


@pytest.mark.parametrize("kind", ["mean", "barycentric"])
def test_fixed_transfer_weights_masks_constants_and_gradients(kind):
    mapping = SimpleNamespace(
        n_target=2,
        edge_set=SimpleNamespace(
            sender=torch.tensor([0, 1, 2, 1, 2, 3]),
            receiver=torch.tensor([0, 0, 0, 1, 1, 1]),
            edge_attr=torch.tensor([0.2, 0.3, 0.5, 0.1, 0.6, 0.3])[:, None],
        ),
        metadata={"kind": kind, "weight_column": 0},
    )
    transfer = FixedTransfer(mapping).double()
    values = torch.tensor([[[1.0], [3.0], [5.0], [9.0]]], dtype=torch.float64)
    expected = [3.0, 17 / 3] if kind == "mean" else [3.6, 6.0]
    torch.testing.assert_close(
        transfer(values)[0, :, 0], torch.tensor(expected).double()
    )
    torch.testing.assert_close(
        transfer(values * 0 + 7), torch.full((1, 2, 1), 7.0).double()
    )
    torch.testing.assert_close(transfer(5 * values + 3), 5 * transfer(values) + 3)

    # A partial wet fraction changes source averaging, never the output amplitude.
    values = values.repeat(2, 1, 1)
    source_mask = torch.tensor([[1.0, 0.5, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    target_mask = torch.tensor([[0.2, 0.7], [1.0, 0.0]])
    values[source_mask == 0] = float("nan")
    values.requires_grad_()
    output = transfer(values, source_mask=source_mask, target_mask=target_mask)
    expected = [5 / 3, 7.0] if kind == "mean" else [0.65 / 0.35, 2.85 / 0.35]
    torch.testing.assert_close(output[0, :, 0], torch.tensor(expected).double())
    assert torch.count_nonzero(output[1]) == 0
    output.sum().backward()
    assert torch.isfinite(values.grad).all()
    assert torch.count_nonzero(values.grad[source_mask == 0]) == 0
    assert (values.grad[source_mask > 0] > 0).all()
    target_mask[0, 1] = 0
    assert (
        transfer(values, source_mask=source_mask, target_mask=target_mask)[0, 1, 0] == 0
    )


def test_initialized_bypasses_preserve_constant_fields_and_affine_signal(geometry):
    model = Autoencoder(
        2,
        geometry,
        (18, 36),
        statics=torch.randn(2, 18, 36),
        width=2,
        latent_channels=2,
        refiners=(0, 0),
        transfer_bypass=True,
    )
    with torch.no_grad():
        for linear in (
            model.encoder.input_projection,
            model.encoder.latent_projection,
            model.decoder.latent_expand,
            model.decoder.output_projection,
        ):
            linear.weight.copy_(torch.eye(2))
            linear.bias.zero_()
        for parameter in model.encoder.position.parameters():
            parameter.zero_()
    month, co2 = torch.randn(2, 2), torch.randn(2, 1)
    constant = torch.tensor([4.0, 7.0])[None, :, None, None].expand(2, 2, 18, 36)
    prediction, latent = model(constant, month, co2)
    torch.testing.assert_close(prediction, constant)
    torch.testing.assert_close(latent, torch.tensor([4.0, 7.0]).expand_as(latent))
    # With zero learned corrections this path is affine, regardless of conditioning.
    state = torch.randn(2, 2, 18, 36, requires_grad=True)
    baseline, _ = model(state, month, co2)
    changed, _ = model(3 * state + 4, month + 1, co2 + 10)
    torch.testing.assert_close(changed, 3 * baseline + 4)
    baseline.square().mean().backward()
    assert torch.isfinite(state.grad).all() and state.grad.abs().sum() > 0
    assert (baseline[0] - baseline[1]).abs().max() > 1e-3


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("condition_transfers", [True, False])
def test_transfer_corrections_learn_without_changing_fixed_weights(
    geometry, masked, condition_transfers
):
    torch.manual_seed(8)
    model = Autoencoder(
        2,
        geometry,
        (18, 36),
        statics=torch.randn(2, 18, 36),
        width=8,
        refiners=(1, 1),
        transfer_bypass=True,
        mask_aware=masked,
        condition_transfers=condition_transfers,
    )
    fixed = [*model.encoder.down_bypass, *model.decoder.up_bypass]
    original = [module.weight.clone() for module in fixed]
    assert all(not list(module.parameters()) for module in fixed)
    state = torch.randn(2, 2, 18, 36)
    if masked:
        state[:, :, :, :12] = float("nan")
    month, co2 = torch.randn(2, 2), torch.randn(2, 1)
    valid = torch.isfinite(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    transfers = [*model.encoder.down, *model.decoder.up]
    for step in range(2):
        optimizer.zero_grad()
        prediction, _ = model(state, month, co2)
        (prediction[valid] - state[valid]).square().mean().backward()
        for layer in transfers:
            assert layer.out_proj.weight.grad.abs().sum() > 0
            if step == 1:
                assert layer.source_proj.weight.grad.abs().sum() > 0
                assert layer.kernel_mlp.net[-1].weight.grad.abs().sum() > 0
        optimizer.step()
    # Grid FiLM is active only when transfers are conditioned. Mesh refiners
    # still train their month/static/CO2 conditioning in both experiments.
    if condition_transfers:
        assert model.encoder.film[0].static[-1].weight.grad.abs().sum() > 0
        assert model.encoder.film[0].co2_shift.weight.grad.abs().sum() > 0
    else:
        assert model.encoder.film[0].static[-1].weight.grad is None
        assert model.encoder.film[0].co2_shift.weight.grad is None
    for film in model.encoder.film[1:]:
        assert film.static[-1].weight.grad.abs().sum() > 0
        assert film.month_affine[-1].weight.grad.abs().sum() > 0
        assert film.co2_shift.weight.grad.abs().sum() > 0
    for module, expected in zip(fixed, original):
        torch.testing.assert_close(module.weight, expected, atol=0, rtol=0)


def test_old_constructor_records_keep_old_transfer_behavior(geometry):
    import xarray as xr

    coordinates = xr.Dataset(
        coords={
            "lat": torch.arange(-85, 90, 10).numpy(),
            "lon": torch.arange(5, 360, 10).numpy(),
        }
    )
    statics = torch.randn(2, 18, 36)
    model = Autoencoder(
        2, geometry, (18, 36), statics=statics, width=8, refiners=(1, 1)
    )
    parameters = autoencoder_parameters(model)
    assert "transfer_bypass" not in parameters
    restored = build_autoencoder(
        parameters, coordinates, 2, "cpu", static_fields=statics
    )
    restored.load_state_dict(model.state_dict())
    assert not restored.encoder.transfer_bypass and not restored.decoder.transfer_bypass
    assert (
        not restored.encoder.condition_transfers
        and not restored.decoder.condition_transfers
    )
    state, month, co2 = torch.randn(2, 2, 18, 36), torch.randn(2, 2), torch.randn(2, 1)
    for actual, expected in zip(restored(state, month, co2), model(state, month, co2)):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_conditioning_ablation_starts_with_identical_weights_and_predictions(geometry):
    statics = torch.randn(2, 18, 36)
    models = []
    rng_states = []
    for condition in (True, False):
        torch.manual_seed(105)
        models.append(
            Autoencoder(
                2,
                geometry,
                (18, 36),
                statics=statics,
                width=8,
                refiners=(1, 1),
                transfer_bypass=True,
                condition_transfers=condition,
            )
        )
        rng_states.append(torch.get_rng_state())
    torch.testing.assert_close(rng_states[0], rng_states[1], atol=0, rtol=0)
    for name, expected in models[0].state_dict().items():
        torch.testing.assert_close(
            models[1].state_dict()[name], expected, atol=0, rtol=0
        )
    parameters = [autoencoder_parameters(model) for model in models]
    assert "condition_transfers" not in parameters[0]  # preserve existing run records
    assert parameters[1].pop("condition_transfers") is False
    assert parameters[0] == parameters[1]
    state, month, co2 = torch.randn(2, 2, 18, 36), torch.randn(2, 2), torch.randn(2, 1)
    for actual, expected in zip(
        models[1](state, month, co2), models[0](state, month, co2)
    ):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("condition_transfers", [True, False])
def test_learned_transfers_receive_the_intended_features(geometry, condition_transfers):
    model = Autoencoder(
        2,
        geometry,
        (18, 36),
        statics=torch.randn(2, 18, 36),
        width=8,
        refiners=(1, 1),
        transfer_bypass=True,
        condition_transfers=condition_transfers,
    )
    month, co2 = torch.randn(2, 2), torch.randn(2, 1)
    handles = []
    pairs = []
    for bypasses, transfers, films in (
        (model.encoder.down_bypass, model.encoder.down, model.encoder.film[:-1]),
        (
            model.decoder.up_bypass,
            model.decoder.up,
            list(reversed(model.decoder.film[1:])),
        ),
    ):
        for bypass, transfer, film in zip(bypasses, transfers, films):
            pair = {}
            pairs.append(pair)
            handles.append(
                bypass.register_forward_pre_hook(
                    lambda module, args, pair=pair: pair.update(
                        raw=args[0].detach().clone()
                    )
                )
            )
            handles.append(
                transfer.register_forward_pre_hook(
                    lambda module, args, pair=pair, film=film: pair.update(
                        learned=args[0].detach().clone(),
                        expected=(
                            film(pair["raw"], month, co2).detach()
                            if condition_transfers
                            else pair["raw"]
                        ),
                    )
                )
            )
    model(torch.randn(2, 2, 18, 36), month, co2)
    for handle in handles:
        handle.remove()
    for pair in pairs:
        torch.testing.assert_close(pair["learned"], pair["expected"])
        if condition_transfers:
            assert not torch.allclose(pair["learned"], pair["raw"])


def test_conditioned_transfers_without_bypasses_have_signal_and_gradients(geometry):
    torch.manual_seed(21)
    model = Autoencoder(
        2,
        geometry,
        (18, 36),
        statics=torch.randn(2, 18, 36),
        width=8,
        refiners=(0, 0),
        transfer_bypass=False,
        condition_transfers=True,
    )
    assert not model.encoder.down_bypass and not model.decoder.up_bypass
    assert not any(isinstance(module, FixedTransfer) for module in model.modules())
    # With no refiners, every FiLM call must feed exactly one learned transfer;
    # there must be no extra final-grid FiLM activation.
    events, handles = [], []
    for film in model.encoder.film:
        handles.append(
            film.register_forward_hook(
                lambda module, args, output: events.append(
                    ("film", output.detach().clone())
                )
            )
        )
    for transfer in [*model.encoder.down, *model.decoder.up]:
        assert torch.count_nonzero(transfer.out_proj.weight) > 0
        handles.append(
            transfer.register_forward_pre_hook(
                lambda module, args: events.append(
                    ("transfer", args[0].detach().clone())
                )
            )
        )
    state = torch.randn(2, 2, 18, 36, requires_grad=True)
    prediction, _ = model(state, torch.randn(2, 2), torch.randn(2, 1))
    for handle in handles:
        handle.remove()
    assert len(events) == 8
    for (kind1, conditioned), (kind2, transferred) in zip(events[::2], events[1::2]):
        assert (kind1, kind2) == ("film", "transfer")
        torch.testing.assert_close(conditioned, transferred, atol=0, rtol=0)
    prediction.square().mean().backward()
    assert torch.isfinite(state.grad).all() and state.grad.abs().sum() > 0
    assert model.encoder.input_projection.weight.grad.abs().sum() > 0
    for transfer in [*model.encoder.down, *model.decoder.up]:
        assert transfer.out_proj.weight.grad.abs().sum() > 0
        assert transfer.source_proj.weight.grad.abs().sum() > 0


def test_no_bypass_conditioning_changes_no_initial_weights(geometry):
    statics = torch.randn(2, 18, 36)
    models = []
    rng = []
    for condition in (False, True):
        torch.manual_seed(105)
        models.append(
            Autoencoder(
                2,
                geometry,
                (18, 36),
                statics=statics,
                width=8,
                refiners=(1, 1),
                transfer_bypass=False,
                condition_transfers=condition,
            )
        )
        rng.append(torch.get_rng_state())
    torch.testing.assert_close(rng[0], rng[1], atol=0, rtol=0)
    for name, expected in models[0].state_dict().items():
        torch.testing.assert_close(
            models[1].state_dict()[name], expected, atol=0, rtol=0
        )
    old_parameters, new_parameters = [autoencoder_parameters(model) for model in models]
    assert "transfer_bypass" not in new_parameters
    assert new_parameters.pop("condition_transfers") is True
    assert new_parameters == old_parameters
