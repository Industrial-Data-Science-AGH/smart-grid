"""Sliced Isotropic Gaussian Regularizer (SIGReg) for collapse-free JEPA training.

Implements the Epps-Pulley characteristic-function test along random 1D unit
projections (Cramer-Wold slicing), following LeJEPA / LeWorldModel. Pushing the
batch embedding distribution toward N(0, I) prevents both full representation
collapse and dimensional collapse without EMA target encoders or stop-gradients.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sigreg_loss(
    z: torch.Tensor,
    num_slices: int = 64,
    num_integration_points: int = 17,
    t_max: float = 3.0,
    scale_by_batch: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Compute the Sliced Isotropic Gaussian Regularizer (SIGReg) loss.

    Computes the Epps-Pulley statistic between random 1D projections of ``z``
    and the standard normal N(0, 1) using pure real ``float32`` arithmetic so
    it stays numerically accurate under ``bfloat16`` / ``float16`` autocast and
    ``torch.compile``.

    Args:
        z: Latent tensor of shape ``(..., D)``. Leading dimensions are flattened
            into the sample batch dimension ``N``.
        num_slices: Number of random unit projection directions ``M``.
        num_integration_points: Quadrature nodes on ``[0, t_max]`` (exploits
            even symmetry of the Epps-Pulley integrand on ``[-t_max, t_max]``).
        t_max: Upper integration limit for the characteristic function argument.
        scale_by_batch: Multiply integrated statistic by ``N`` (as in LeJEPA /
            LeWorldModel so per-sample gradients remain O(1) across batch sizes).
        generator: Optional PyTorch RNG for deterministic testing.

    Returns:
        Scalar ``float32`` loss tensor.
    """
    if z.ndim < 2:
        raise ValueError(f"Expected z with at least 2 dims (N, D), got shape {tuple(z.shape)}")

    # Compute statistics in float32 even when called inside bf16/fp16 autocast.
    z_flat = z.reshape(-1, z.shape[-1]).float()
    n_samples, dim = z_flat.shape
    if n_samples < 2:
        raise ValueError(f"SIGReg requires at least 2 samples in batch, got {n_samples}")

    device = z_flat.device

    # 1. Sample random unit directions A on S^{D-1}: shape (D, M)
    dirs = torch.randn((dim, num_slices), device=device, dtype=torch.float32, generator=generator)
    dirs = F.normalize(dirs, p=2, dim=0, eps=1e-12)

    # 2. Project batch onto slices: shape (N, M)
    proj = z_flat @ dirs

    # 3. Positive half-grid t in [0, t_max] (integrand is strictly even in t)
    t = torch.linspace(0.0, t_max, num_integration_points, device=device, dtype=torch.float32)
    phi_target = torch.exp(-0.5 * t.square())  # N(0, 1) characteristic fn: (T,)

    # 4. Empirical characteristic function via real cos/sin: shape (M, T)
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (N, M, T)
    ecf_real = torch.cos(angles).mean(dim=0)        # (M, T)
    ecf_imag = torch.sin(angles).mean(dim=0)        # (M, T)

    # 5. Weighted squared modulus |ECF(t) - phi(t)|^2 * phi(t)
    diff_sq = (ecf_real - phi_target.unsqueeze(0)).square() + ecf_imag.square()
    weighted = diff_sq * phi_target.unsqueeze(0)

    # 6. Trapezoidal integration on [-t_max, t_max] = 2 * integral on [0, t_max]
    integral = 2.0 * torch.trapz(weighted, t, dim=-1)  # (M,)
    loss = integral.mean()

    if scale_by_batch:
        loss = loss * n_samples
    return loss


class SIGRegLoss(nn.Module):
    """Stateful ``nn.Module`` wrapper around :func:`sigreg_loss` with cached quadrature grid."""

    def __init__(
        self,
        num_slices: int = 64,
        num_integration_points: int = 17,
        t_max: float = 3.0,
        scale_by_batch: bool = True,
    ) -> None:
        super().__init__()
        self.num_slices = num_slices
        self.num_integration_points = num_integration_points
        self.t_max = t_max
        self.scale_by_batch = scale_by_batch

        t = torch.linspace(0.0, t_max, num_integration_points, dtype=torch.float32)
        phi_target = torch.exp(-0.5 * t.square())
        # Precompute trapezoidal weights on [-t_max, t_max] = 2 * trapz on [0, t_max]
        dt = t_max / max(num_integration_points - 1, 1)
        quad_weights = torch.full_like(t, 2.0 * dt)
        quad_weights[0] = dt
        quad_weights[-1] = dt

        self.register_buffer("t_grid", t, persistent=False)
        self.register_buffer("phi_target", phi_target, persistent=False)
        self.register_buffer("weighted_quad", quad_weights * phi_target, persistent=False)

    def forward(
        self,
        z: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if z.ndim < 2:
            raise ValueError(f"Expected z with at least 2 dims (N, D), got shape {tuple(z.shape)}")

        z_flat = z.reshape(-1, z.shape[-1]).float()
        n_samples, dim = z_flat.shape
        if n_samples < 2:
            raise ValueError(f"SIGReg requires at least 2 samples in batch, got {n_samples}")

        dirs = torch.randn(
            (dim, self.num_slices),
            device=z_flat.device,
            dtype=torch.float32,
            generator=generator,
        )
        dirs = F.normalize(dirs, p=2, dim=0, eps=1e-12)
        proj = z_flat @ dirs  # (N, M)

        angles = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)  # (N, M, T)
        ecf_real = torch.cos(angles).mean(dim=0)
        ecf_imag = torch.sin(angles).mean(dim=0)

        diff_sq = (ecf_real - self.phi_target.unsqueeze(0)).square() + ecf_imag.square()
        integral = (diff_sq * self.weighted_quad.unsqueeze(0)).sum(dim=-1)  # (M,)
        loss = integral.mean()

        if self.scale_by_batch:
            loss = loss * n_samples
        return loss


@torch.no_grad()
def latent_health_metrics(z: torch.Tensor) -> dict[str, float]:
    """Diagnostic metrics to detect representation or dimensional collapse.

    Args:
        z: Latent tensor of shape ``(..., D)``.

    Returns:
        Dictionary with per-dimension std stats, mean norm, off-diagonal
        correlation magnitude, and spectral effective rank (in ``[1, D]``).
    """
    z_flat = z.reshape(-1, z.shape[-1]).float()
    n_samples, dim = z_flat.shape
    z_centered = z_flat - z_flat.mean(dim=0, keepdim=True)
    stds = z_centered.std(dim=0, unbiased=False)

    # Effective rank via Shannon entropy of singular value distribution (Roy & Vetterli, 2007)
    svals = torch.linalg.svdvals(z_centered / math.sqrt(max(n_samples, 1)))
    p_sum = svals.sum().clamp_min(1e-12)
    p_norm = (svals / p_sum).clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p_norm * torch.log(p_norm)).sum()).item())

    return {
        "latent/std_mean": float(stds.mean().item()),
        "latent/std_min": float(stds.min().item()),
        "latent/std_max": float(stds.max().item()),
        "latent/norm_mean": float(z_flat.norm(dim=-1).mean().item()),
        "latent/effective_rank": eff_rank,
        "latent/rank_ratio": eff_rank / float(dim),
    }
