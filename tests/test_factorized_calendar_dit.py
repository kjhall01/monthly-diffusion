"""Calendar chronology, conditioning placement and differentiable round trips."""

import numpy as np
import pytest
import torch
import xarray as xr

from monthly_diffusion.diffusion import (
    FrozenDiTBlock,
    calendar_one_hot,
)
from monthly_diffusion.rollout import month_features


def test_calendar_roles_and_year_wrap():
    dates = xr.DataArray(xr.date_range("1999-11", periods=14, freq="MS"), dims="time")
    month = month_features(dates)
    calendar = torch.cat((month[1:-1], month[:-2], month[2:]), -1)
    encoded = calendar_one_hot(calendar).reshape(-1, 3, 12)
    assert encoded.dtype == calendar.dtype
    torch.testing.assert_close(encoded.sum(-1), torch.ones(12, 3))
    expected = (
        np.column_stack(
            (
                dates.dt.month.values[1:-1],
                dates.dt.month.values[:-2],
                dates.dt.month.values[2:],
            )
        )
        - 1
    )
    np.testing.assert_array_equal(encoded.argmax(-1), expected)
    # December history predicts January, not December or February.
    assert encoded[0].argmax(-1).tolist() == [11, 10, 0]
    with pytest.raises(ValueError, match="sin/cos"):
        calendar_one_hot(torch.zeros(2, 2))


def test_factorized_film_preserves_negative_skip_and_has_independent_heads():
    block = FrozenDiTBlock(8, 2, 1.55, calendar_width=16).double()
    with torch.no_grad():
        for layer in (
            block.self_attention.out_proj,
            block.cross_attention.out_proj,
            block.ffn.net[-1],
        ):
            layer.weight.zero_()
            layer.bias.zero_()
        for head in (block.film.month, block.film.noise_level, block.film.co2_shift):
            head.weight.zero_()
            head.bias.zero_()
        block.film.month.bias[:8].fill_(0.25)
        block.film.noise_level.bias[:8].fill_(0.5)
        block.film.month.bias[8:].fill_(2)
        block.film.co2_shift.bias.fill_(-3)
    x = (30 * torch.randn(2, 12, 8, dtype=torch.float64)).requires_grad_()
    conditions = (
        torch.randn(2, 16, dtype=torch.float64),
        torch.randn(2, 8, dtype=torch.float64),
        torch.randn(2, 8, dtype=torch.float64),
    )
    actual = block(x, torch.randn_like(x), conditions)
    torch.testing.assert_close(actual, 1.75 * x - 1, rtol=0, atol=0)
    actual.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 1.75), rtol=0, atol=0)
