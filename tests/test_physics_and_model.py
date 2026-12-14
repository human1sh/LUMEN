from __future__ import annotations

import pytest
import torch

from src.model import DualBranchPhysicsUNet, count_parameters
from src.physics import PhysicsGuidedNTLLoss, PSFBlockForwardOperator, make_gaussian_kernel2d


def test_psf_forward_operator_conserves_constant_field() -> None:
    kernel = make_gaussian_kernel2d(sigma=1.5)
    assert torch.isclose(kernel.sum(), torch.tensor(1.0), atol=1e-6)

    op = PSFBlockForwardOperator(scale=16, psf_sigma=1.5)
    const_hr = torch.full((2, 1, 64, 64), 42.5)
    lr = op(const_hr)
    assert lr.shape == (2, 1, 4, 4)
    assert torch.allclose(lr, torch.full((2, 1, 4, 4), 42.5), atol=1e-4)


@pytest.mark.parametrize("scale,hr_size", [(16, 64), (4, 32)])
def test_dual_branch_unet_forward_and_flux_anchor(scale: int, hr_size: int) -> None:
    lr_size = hr_size // scale
    model = DualBranchPhysicsUNet(in_optical_ch=5, in_ntl_ch=1, base_ch=8, scale=scale)
    model.eval()
    assert count_parameters(model) > 10_000

    opt = torch.rand(2, 5, hr_size, hr_size)
    ntl_lr = torch.rand(2, 1, lr_size, lr_size) * 100.0 + 5.0
    with torch.no_grad():
        pred_hr = model(opt, ntl_lr)

    assert pred_hr.shape == (2, 1, hr_size, hr_size)
    assert float(pred_hr.min()) >= 0.0
    # Bounded gamma in [0.94, 1.06] guarantees initial flux conservation within ~7%
    reagg = PSFBlockForwardOperator.exact_block_aggregate(pred_hr, scale)
    rel_err = float((reagg - ntl_lr).abs().sum() / ntl_lr.sum())
    assert rel_err < 0.07


def test_physics_loss_backward_pass() -> None:
    model = DualBranchPhysicsUNet(in_optical_ch=5, in_ntl_ch=1, base_ch=8, scale=16)
    criterion = PhysicsGuidedNTLLoss(scale=16, psf_sigma=1.5, w_tail_imbalance=1.5)

    opt = torch.rand(2, 5, 64, 64)
    opt[:, 3] = torch.linspace(-0.2, 0.8, 64).view(1, 1, 64).expand(2, 64, 64)
    opt[:, 4] = torch.linspace(-0.5, 0.3, 64).view(1, 64, 1).expand(2, 64, 64)
    ntl_lr = torch.rand(2, 1, 4, 4) * 80.0 + 5.0
    valid = torch.ones(2, 1, 64, 64)

    pred_hr = model(opt, ntl_lr)
    loss, metrics = criterion(pred_hr, ntl_lr, opt, valid)
    assert torch.isfinite(loss)
    assert {"loss_total", "loss_flux", "rel_flux_blk", "loss_water", "loss_veg", "loss_tv", "loss_prior", "loss_tail"} <= set(
        metrics.keys()
    )
    assert metrics["loss_tail"] > 0.0

    loss.backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0
