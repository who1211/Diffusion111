# Code/models/gadm.py
from typing import Dict, Optional

import torch
import torch.nn as nn

from .diffusion import DenoiseMLP, GaussianDiffusion


class GADM(nn.Module):
    """
    Graph-aware Diffusion Model:
    - diff_adj:   针对静态邻接矩阵 A_real
    - diff_feat:  针对静态节点特征 x_full (imputation)
    - diff_dyn:   针对动态邻接序列 dyn_adj (可选，如果有 GT)
    """

    def __init__(self,
                 cond_dim: int,
                 node_num: int,
                 feat_static_dim: int,
                 dyn_len_prior: int = 10,
                 diffusion_steps: int = 1000):
        super().__init__()
        self.node_num = node_num
        self.feat_static_dim = feat_static_dim
        self.dyn_len_prior = dyn_len_prior

        adj_dim = node_num * node_num
        feat_dim = node_num * feat_static_dim
        dyn_dim = dyn_len_prior * node_num * node_num

        # 三个 denoiser
        self.net_adj = DenoiseMLP(adj_dim, cond_dim)
        self.net_feat = DenoiseMLP(feat_dim, cond_dim)
        self.net_dyn = DenoiseMLP(dyn_dim, cond_dim)

        self.diff_adj = GaussianDiffusion(self.net_adj, timesteps=diffusion_steps)
        self.diff_feat = GaussianDiffusion(self.net_feat, timesteps=diffusion_steps)
        self.diff_dyn = GaussianDiffusion(self.net_dyn, timesteps=diffusion_steps)

    def forward(self,
                e_cond: torch.Tensor,
                adj_real: torch.Tensor,
                x_full: torch.Tensor,
                missing_mask: torch.Tensor,
                dyn_adj_real: Optional[torch.Tensor] = None
                ) -> (Dict[str, torch.Tensor], Dict[str, torch.Tensor]):
        """
        e_cond:       [B, D]
        adj_real:     [B, N, N]
        x_full:       [B, N, F_static]
        missing_mask: [B, N, F_static]
        dyn_adj_real: [B, T_prior, N, N] (可选)
        """
        # ✅ 保险：把所有输入中的 NaN/Inf 清掉
        adj_real = torch.nan_to_num(adj_real, nan=0.0, posinf=0.0, neginf=0.0)
        x_full = torch.nan_to_num(x_full, nan=0.0, posinf=0.0, neginf=0.0)
        missing_mask = torch.nan_to_num(missing_mask, nan=0.0, posinf=0.0, neginf=0.0)
        B, N, _ = adj_real.shape
        device = adj_real.device

        # --------- 训练 loss 部分 ---------
        # 1) 静态邻接
        adj_vec = adj_real.view(B, -1)                          # [B, N*N]
        loss_adj = self.diff_adj(adj_vec, e_cond)               # 标准 diffusion loss

        # 2) 静态特征 (只在缺失位置上计算 loss)
        feat_vec = x_full.view(B, -1)                           # [B, N*F]
        feat_mask_vec = missing_mask.view(B, -1)                # [B, N*F] 1=missing
        loss_feat = self.diff_feat(feat_vec, e_cond, mask=feat_mask_vec)

        # 3) 动态邻接 (若有 GT)
        if dyn_adj_real is not None:
            dyn_vec = dyn_adj_real.view(B, -1)
            loss_dyn = self.diff_dyn(dyn_vec, e_cond)
        else:
            loss_dyn = torch.tensor(0.0, device=device)

        # --------- 采样，生成先验 & 补全 ---------
        with torch.no_grad():
            # 静态结构先验 + 合成样本
            adj_sample_vec = self.diff_adj.sample(e_cond,
                                                  shape=adj_vec.shape,
                                                  device=device)
            A_prior = adj_sample_vec.view(B, N, N)
            # 对称化 + [0,1] 归一
            A_prior = (A_prior + A_prior.transpose(1, 2)) / 2.0
            A_prior = torch.sigmoid(A_prior)
            A_synth = A_prior.clone()

            # 静态特征重建 & 补全
            feat_sample_vec = self.diff_feat.sample(e_cond,
                                                    shape=feat_vec.shape,
                                                    device=device)
            x_sample = feat_sample_vec.view(B, N, self.feat_static_dim)
            # 只使用缺失位置的预测
            x_missing_pred = x_sample * missing_mask

            # 动态先验
            dyn_sample_vec = self.diff_dyn.sample(e_cond,
                                                  shape=(B, self.dyn_len_prior * N * N),
                                                  device=device)
            G_prior = dyn_sample_vec.view(B, self.dyn_len_prior, N, N)
            G_prior = torch.sigmoid(G_prior)

        out = {
            "A_prior": A_prior,
            "A_synth": A_synth,
            "x_missing_pred": x_missing_pred,
            "G_prior": G_prior,
        }

        losses = {
            "loss_adj": loss_adj,
            "loss_feat": loss_feat,
            "loss_dyn": loss_dyn
        }
        return out, losses
