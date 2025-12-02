# Code/models/diffusion.py
# DDPM 高斯扩散实现
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """
    sinusoidal 时间步编码，形状 [B, dim]
    timesteps: [B] int64
    """
    half = dim // 2
    timesteps = timesteps.float()
    device = timesteps.device

    freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half, device=device).float() / half
    )
    args = timesteps[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class DenoiseMLP(nn.Module):
    """
    对任意向量数据进行 denoising 的简单 MLP，
    输入: x_t (噪声数据) + t_emb + cond。
    """

    def __init__(self,
                 data_dim: int,
                 cond_dim: int,
                 hidden_dim: int = 512,
                 time_emb_dim: int = 128):
        super().__init__()
        self.data_dim = data_dim
        self.cond_dim = cond_dim
        self.time_emb_dim = time_emb_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.fc1 = nn.Linear(data_dim + cond_dim + hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, data_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x_t: [B, data_dim]
        t:   [B] int64 timestep
        cond: [B, cond_dim]
        """
        t_emb = timestep_embedding(t, self.time_emb_dim)   # [B, time_emb_dim]
        t_h = self.time_mlp(t_emb)                         # [B, hidden_dim]

        h = torch.cat([x_t, cond, t_h], dim=-1)            # [B, data_dim+cond+hidden]
        h = F.silu(self.fc1(h))
        h = F.silu(self.fc2(h))
        eps_pred = self.fc_out(h)                          # [B, data_dim]
        return eps_pred


def _extract(a: torch.Tensor, t: torch.Tensor, x_shape):
    """
    从长度 T 的向量 a 中取出 batch 对应的 t 索引，并 reshape 到 x_shape.
    """
    b = t.shape[0]
    out = a.gather(-1, t)
    return out.view(b, *([1] * (len(x_shape) - 1)))


class GaussianDiffusion(nn.Module):
    """
    标准 DDPM 高斯扩散，实现噪声预测训练和逐步采样。
    """

    def __init__(self,
                 model: nn.Module,
                 timesteps: int = 1000,
                 beta_start: float = 1e-4,
                 beta_end: float = 0.02):
        super().__init__()
        self.model = model
        self.timesteps = timesteps

        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], dtype=torch.float32), alphas_cumprod[:-1]], dim=0
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod",
                             torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod",
                             torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod",
                             torch.sqrt(1.0 / alphas_cumprod - 1.0))

    def q_sample(self,
                 x_start: torch.Tensor,
                 t: torch.Tensor,
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        q(x_t | x_0)
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_ac = _extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_om = _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_ac * x_start + sqrt_om * noise

    def p_losses(self,
                 x_start: torch.Tensor,
                 cond: torch.Tensor,
                 t: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        噪声预测训练目标: E[ || eps - eps_theta(x_t, t, cond) ||^2 ]
        mask: [B, data_dim]，用于只在缺失位置上计算 loss（imputation）
        """
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        eps_pred = self.model(x_noisy, t, cond)

        if mask is not None:
            # 把 mask 展平为与 x 向量一致
            loss = ((noise - eps_pred) ** 2 * mask).sum() / (mask.sum() + 1e-8)
        else:
            loss = F.mse_loss(eps_pred, noise)
        return loss

    def forward(self,
                x_start: torch.Tensor,
                cond: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        训练接口: 随机采样 t, 返回 loss。
        x_start: [B, data_dim]
        cond:    [B, cond_dim]
        mask:    [B, data_dim] / None
        """
        b = x_start.shape[0]
        device = x_start.device
        t = torch.randint(0, self.timesteps, (b,), device=device).long()
        return self.p_losses(x_start, cond, t, mask)

    @torch.no_grad()
    def p_sample(self,
                 x: torch.Tensor,
                 cond: torch.Tensor,
                 t: torch.Tensor) -> torch.Tensor:
        """
        单步反向采样 p(x_{t-1} | x_t)
        """
        betas_t = _extract(self.betas, t, x.shape)
        sqrt_om = _extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_ac = _extract(self.sqrt_recip_alphas_cumprod, t, x.shape)

        eps_theta = self.model(x, t, cond)
        model_mean = sqrt_recip_ac * (x - betas_t / sqrt_om * eps_theta)

        if (t == 0).all():
            return model_mean

        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(betas_t) * noise

    @torch.no_grad()
    def sample(self,
               cond: torch.Tensor,
               shape,
               device: Optional[str] = None) -> torch.Tensor:
        """
        从标准正态出发逐步采样得到 x_0。
        cond:  [B, cond_dim]
        shape: (B, data_dim)
        """
        if device is None:
            device = cond.device
        b = shape[0]
        x = torch.randn(shape, device=device)

        for i in reversed(range(self.timesteps)):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, cond, t)
        return x
