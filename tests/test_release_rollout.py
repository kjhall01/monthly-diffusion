"""The public script starts from observations and resumes exact latent state."""

import numpy as np
import pytest
import torch
import xarray as xr

from monthly_diffusion.checkpoints import load_checkpoint


def test_arbitrary_month_constant_forcing_and_exact_resume(
    tiny_data, tmp_path, train_small_run, run_script, monkeypatch
):
    model = train_small_run(tiny_data, tmp_path / "ae")
    run = tmp_path / "ae/transition_factorized_2blocks"
    options = dict(
        RUN=run,
        FIRST_MONTH="1967-03",
        MONTHS=14,
        MEMBERS=2,
        SEED=41,
        CONSTANT_CO2_PPM=345.0,
        SAMPLER_TIMESTEPS=(999, 500, 0),
        DEVICE="cpu",
        THREADS=1,
    )
    from monthly_diffusion import checkpoints

    save = checkpoints.atomic_save

    def interrupt_after_chunk(value, path):
        save(value, path)
        if path.name == "chunk-00000.pt":
            raise KeyboardInterrupt

    interrupted, complete = tmp_path / "interrupted", tmp_path / "complete"
    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "atomic_save", interrupt_after_chunk)
        with pytest.raises(KeyboardInterrupt):
            run_script("generate_rollout", OUTPUT=interrupted, **options)
    run_script("generate_rollout", OUTPUT=interrupted, **options)
    run_script("generate_rollout", OUTPUT=complete, **options)
    for i, months in ((0, 12), (1, 2)):
        a = load_checkpoint(interrupted / f"chunk-{i:05d}.pt")
        b = load_checkpoint(complete / f"chunk-{i:05d}.pt")
        for c in ("atmosphere", "ocean"):
            xr.testing.assert_identical(a[c], b[c])
            assert a[c].sizes["time"] == months
        assert "noise" not in a  # No monthly noise archive.
        torch.testing.assert_close(
            a["restart"]["noise"], b["restart"]["noise"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            a["restart"]["history"], b["restart"]["history"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            a["restart"]["rng"]["torch"], b["restart"]["rng"]["torch"], rtol=0, atol=0
        )
    # Constant forcing must not retroactively change the encoded observations.
    atmosphere, ocean, _, co2, _ = tiny_data
    dates = slice("1967-01", "1967-02")
    encoded = model.encode(atmosphere.sel(time=dates), ocean.sel(time=dates), co2=co2)
    initial = load_checkpoint(complete / "initial_state.pt")
    for saved, expected in zip(initial["history"], encoded):
        np.testing.assert_allclose(
            saved[0], expected.values[::-1], rtol=1e-5, atol=1e-6
        )
    assert load_checkpoint(complete / "chunk-00001.pt")["restart"]["step"] == 14
    with pytest.raises(ValueError):
        run_script("generate_rollout", OUTPUT=complete, **dict(options, MEMBERS=3))

    # Inference and selected-chunk decode must work with both latent caches absent.
    from monthly_diffusion.loading import decode_chunk, load_models

    before = decode_chunk(run, complete / "chunk-00001.pt", device="cpu")
    for component in ("atmosphere", "ocean"):
        (tmp_path / "ae" / component / "latents.pt").unlink()
    restored = load_models(run, device="cpu")
    after = decode_chunk(run, complete / "chunk-00001.pt", device="cpu")
    xr.testing.assert_identical(after, before)
