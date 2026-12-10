import numpy as np
import pytest
import torch
from monthly_diffusion.autoencoder import Autoencoder
from monthly_diffusion.mesh import build_mesh_hierarchy
from workflows.analysis.regional_decoder import crop_decoder


@pytest.mark.parametrize(
    "bypass,policy", [(False, "legacy"), (False, "support"), (True, "support")]
)
def test_regional_decoding_preserves_global_mask_and_features(bypass, policy):
    torch.manual_seed(9)
    geometry = build_mesh_hierarchy(nlat=18, nlon=36, mesh_levels=(1, 0))
    ae = Autoencoder(
        3,
        geometry,
        (18, 36),
        statics=torch.randn(2, 18, 36),
        width=8,
        refiners=(1, 1),
        latent_channels=4,
        refiner_mlp_ratio=0,
        residual_film_only=bypass,
        transfer_bypass=bypass,
        condition_transfers=True,
        mask_policy=policy,
        mask_aware=True,
    ).eval()
    # Exercise trained, nonzero FiLM and transfer updates rather than initial zeros.
    with torch.no_grad():
        for p in ae.parameters():
            p.normal_(std=0.15)
    z = torch.randn(2, 12, 4)
    m = torch.randn(2, 2)
    c = torch.randn(2, 1)
    mask = (torch.rand(2, 18, 36) > 0.35).float()
    cells = np.array([0, 4, 35, 130, 200, 500, 647])
    with torch.no_grad():
        expected = ae.decode(z, m, c, node_mask=mask).flatten(2)[:, :, cells]
    crop_decoder(ae, cells)
    with torch.no_grad():
        actual = ae.decode(z, m, c, node_mask=mask).squeeze(2)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
