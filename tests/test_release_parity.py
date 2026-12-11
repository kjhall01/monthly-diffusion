"""Execute identical probes in separate interpreters to avoid import contamination."""

import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch

REFERENCE_COMMIT = "c73f3b7424ed368c625cf91fe47f67b3ad124ee6"


@pytest.mark.parametrize("production", [False, True])
def test_pinned_release_parity(tmp_path, production):
    root = Path(__file__).resolve().parents[1]
    reference = Path(
        os.environ.get("PARITY_REFERENCE", root.parent / "monthly-diffusion-release")
    )
    if not reference.exists():
        pytest.skip("Set PARITY_REFERENCE to a checkout of the pinned commit")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=reference, text=True
    ).strip()
    assert commit == REFERENCE_COMMIT
    winner = os.environ.get("WINNER_RUN")
    if production and not winner:
        pytest.skip("Set WINNER_RUN to the original selected AE run")
    if production:
        import json
        from monthly_diffusion.checkpoints import file_digest

        baseline = json.loads((root / "provenance/baseline.json").read_text())
        for name, record in baseline["files"].items():
            if name.endswith(("model.pt", "setup.pt", "latents.pt")):
                assert file_digest(Path(winner) / name) == record["sha256"], name
    for name, checkout in (("reference", reference), ("clean", root)):
        cmd = [
            sys.executable,
            str(root / "tests/parity_probe.py"),
            "--root",
            str(checkout),
            "--output",
            str(tmp_path / f"{name}.pt"),
        ]
        if production:
            cmd += ["--winner", winner]
        subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True, text=True)
    a = torch.load(tmp_path / "reference.pt", weights_only=False)
    b = torch.load(tmp_path / "clean.pt", weights_only=False)
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
