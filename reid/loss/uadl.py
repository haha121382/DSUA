import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_similarity(f: torch.Tensor, c: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Cosine similarity S(f, C) = (f^T C) / (||f|| * ||C||), Eq. (18)."""
    return F.cosine_similarity(f, c, dim=-1, eps=eps)


def uam_loss(f_adv: torch.Tensor, c_ref: torch.Tensor, margin: float) -> torch.Tensor:
    """Unified Antipodal Margin (UAM) loss, Eq. (19):
        L_UAM(f, C, mu) = [S(f, C) + mu]_+
    """
    sim = cosine_similarity(f_adv, c_ref)
    return F.relu(sim + margin).mean()


def mis_ranking_loss(
    f_mix_adv: torch.Tensor,
    c_mix_pos: torch.Tensor,
    c_mix_neg: torch.Tensor,
    tau: float = 0.05,
) -> torch.Tensor:
    """Centroid-based Mis-Ranking loss, Eqs. (23)-(24):
        Delta_S = S(f_mix^adv, C_mix^p) - S(f_mix^adv, C_mix^n)
        L_mix = ln(1 + exp(Delta_S / tau))
    """
    sim_pos = cosine_similarity(f_mix_adv, c_mix_pos)
    sim_neg = cosine_similarity(f_mix_adv, c_mix_neg)
    delta_s = sim_pos - sim_neg
    return F.softplus(delta_s / tau).mean()


def modality_swap_and_grayscale(
    x_rgb: torch.Tensor,
    x_ir: torch.Tensor,
    p_gray: float = 0.1,
    p_swap: float = 0.1,
):
    """Cross-modality input augmentation (Section 3.4, Eqs. 16-17).

    1. Grayscale conversion on visible images with probability p_gray (p1):
       Y = 0.299 R + 0.587 G + 0.114 B, replicated across 3 channels.
    2. Pair-level modality swapping between identity-matched RGB and IR pairs
       with probability p_swap (p2).
    """
    x_rgb = x_rgb.clone()
    x_ir = x_ir.clone()
    batch_size = x_rgb.size(0)
    device = x_rgb.device

    if p_gray > 0.0:
        gray_mask = torch.rand(batch_size, device=device) < p_gray
        if gray_mask.any():
            rgb_sel = x_rgb[gray_mask]
            y = (
                0.299 * rgb_sel[:, 0:1, :, :]
                + 0.587 * rgb_sel[:, 1:2, :, :]
                + 0.114 * rgb_sel[:, 2:3, :, :]
            )
            x_rgb[gray_mask] = y.expand_as(rgb_sel)

    if p_swap > 0.0:
        swap_mask = torch.rand(batch_size, device=device) < p_swap
        if swap_mask.any():
            tmp_rgb = x_rgb[swap_mask].clone()
            x_rgb[swap_mask] = x_ir[swap_mask]
            x_ir[swap_mask] = tmp_rgb

    return x_rgb, x_ir


class UnifiedAntipodalMarginLoss(nn.Module):
    """Module wrapper for Unified Antipodal Margin (UAM) loss, Eqs. (19), (21), (22)."""

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, f_adv: torch.Tensor, c_ref: torch.Tensor) -> torch.Tensor:
        return uam_loss(f_adv, c_ref, self.margin)


class CentroidMisRankingLoss(nn.Module):
    """Module wrapper for Centroid-based Mis-Ranking loss, Eqs. (23)-(24)."""

    def __init__(self, tau: float = 0.05):
        super().__init__()
        self.tau = tau

    def forward(
        self,
        f_mix_adv: torch.Tensor,
        c_mix_pos: torch.Tensor,
        c_mix_neg: torch.Tensor,
    ) -> torch.Tensor:
        return mis_ranking_loss(f_mix_adv, c_mix_pos, c_mix_neg, tau=self.tau)


class UnifiedAdversarialDistortionLoss(nn.Module):
    """Unified Adversarial Distortion Loss (UADL), Section 3.5, Eq. (26):
        L_total = lambda_rgb * L_RGB + lambda_ir * L_ir + lambda_mix * L_mix
    """

    def __init__(
        self,
        mu1: float = 1.0,
        mu2: float = 0.5,
        tau: float = 0.05,
        lambda_rgb: float = 1.0,
        lambda_ir: float = 1.0,
        lambda_mix: float = 1.0,
    ):
        super().__init__()
        self.rgb_loss_fn = UnifiedAntipodalMarginLoss(margin=mu1)
        self.ir_loss_fn = UnifiedAntipodalMarginLoss(margin=mu2)
        self.mix_loss_fn = CentroidMisRankingLoss(tau=tau)
        self.lambda_rgb = lambda_rgb
        self.lambda_ir = lambda_ir
        self.lambda_mix = lambda_mix

    def loss_rgb(self, f_rgb_adv: torch.Tensor, c_ir_pos: torch.Tensor) -> torch.Tensor:
        return self.rgb_loss_fn(f_rgb_adv, c_ir_pos)

    def loss_ir(self, f_ir_adv: torch.Tensor, c_rgb_pos: torch.Tensor) -> torch.Tensor:
        return self.ir_loss_fn(f_ir_adv, c_rgb_pos)

    def loss_mix(
        self,
        f_mix_adv: torch.Tensor,
        c_mix_pos: torch.Tensor,
        c_mix_neg: torch.Tensor,
    ) -> torch.Tensor:
        return self.mix_loss_fn(f_mix_adv, c_mix_pos, c_mix_neg)

    def combine(
        self,
        l_rgb: torch.Tensor,
        l_ir: torch.Tensor,
        l_mix: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.lambda_rgb * l_rgb
            + self.lambda_ir * l_ir
            + self.lambda_mix * l_mix
        )


class CrossModalityAugmentation(nn.Module):
    """Module wrapper for Cross-Modality Augmentation (Section 3.4)."""

    def __init__(self, p_gray: float = 0.1, p_swap: float = 0.1):
        super().__init__()
        self.p_gray = p_gray
        self.p_swap = p_swap

    def forward(self, x_rgb: torch.Tensor, x_ir: torch.Tensor):
        return modality_swap_and_grayscale(
            x_rgb, x_ir, p_gray=self.p_gray, p_swap=self.p_swap
        )
