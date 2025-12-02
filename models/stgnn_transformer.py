# Code/models/stgnn_transformer.py
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class STGNNTransformer(nn.Module):
    """
    Transformer-based dynamic GNN:
    - 空间：一次简易 GCN (利用 A_prior)
    - 时间：对每个节点序列使用 TransformerEncoder 建模
    - 输出：诊断 logits + 隐式动态图 G_ST (用于与 G_prior 做 L_prior)
    """

    def __init__(self,
                 dyn_in_dim: int,
                 hidden_dim: int,
                 num_classes: int,
                 node_num: int,
                 n_heads: int = 4,
                 num_layers: int = 2):
        super().__init__()
        self.node_num = node_num
        self.hidden_dim = hidden_dim

        # 空间编码：GCN-like
        self.fc_gcn = nn.Linear(dyn_in_dim, hidden_dim)

        # 时间 Transformer：对每个节点的时间序列建模
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer,
                                                      num_layers=num_layers)

        # 分类头
        self.fc_cls = nn.Linear(hidden_dim, num_classes)

        # 生成隐式动态图
        self.proj_q = nn.Linear(hidden_dim, hidden_dim)
        self.proj_k = nn.Linear(hidden_dim, hidden_dim)

    def forward(self,
                dyn_series: torch.Tensor,
                A_prior: torch.Tensor,
                G_prior: Optional[torch.Tensor] = None):
        """
        dyn_series: [B, T, N, F_dyn]
        A_prior:    [B, N, N]
        G_prior:    [B, T_prior, N, N] (可选，仅用于对齐时间长度)
        """
        B, T, N, F_dyn = dyn_series.shape
        device = dyn_series.device

        # -------- 空间编码：每个时间步做一次 GCN --------
        I = torch.eye(N, device=device).unsqueeze(0).expand(B, -1, -1)
        A_tilde = A_prior + I
        D = A_tilde.sum(dim=-1, keepdim=True)
        A_norm = A_tilde / (D + 1e-6)  # [B, N, N]

        # reshape 为 [B*T, N, F_dyn]
        x_t = dyn_series.view(B * T, N, F_dyn)
        A_rep = A_norm.unsqueeze(1).expand(-1, T, -1, -1).contiguous().view(B * T, N, N)
        h = torch.bmm(A_rep, x_t)          # [B*T, N, F_dyn]
        h = F.relu(self.fc_gcn(h))         # [B*T, N, H]

        # 现在每个时间步我们有节点嵌入；我们要在时间上做 transformer:
        # reshape 为 [B*N, T, H]
        h_time = h.view(B, T, N, self.hidden_dim).permute(0, 2, 1, 3)  # [B, N, T, H]
        h_time = h_time.contiguous().view(B * N, T, self.hidden_dim)  # [B*N, T, H]

        h_time_enc = self.temporal_encoder(h_time)                     # [B*N, T, H]

        # 取最后一个时间步的 embedding 作为节点 summary，再池化得到图级表示
        h_last = h_time_enc[:, -1, :]                                  # [B*N, H]
        h_last_graph = h_last.view(B, N, self.hidden_dim).mean(dim=1)  # [B, H]

        logits = self.fc_cls(h_last_graph)                             # [B, C]

        # -------- 生成隐式动态图 G_ST --------
        # h_time_enc: [B*N, T, H] -> [B, T, N, H]
        h_time_enc = h_time_enc.view(B, N, T, self.hidden_dim).permute(0, 2, 1, 3)  # [B, T, N, H]

        Q = self.proj_q(h_time_enc)  # [B, T, N, H]
        K = self.proj_k(h_time_enc)  # [B, T, N, H]

        # 简单 bilinear 相似度作为边权
        # Q @ K^T  -> [B, T, N, N]
        Q_flat = Q.view(B * T, N, self.hidden_dim)
        K_flat = K.view(B * T, N, self.hidden_dim).transpose(1, 2)
        A_st = torch.bmm(Q_flat, K_flat) / (self.hidden_dim ** 0.5)
        A_st = torch.sigmoid(A_st).view(B, T, N, N)

        return {
            "logits": logits,
            "G_ST": A_st,
            "H_time": h_time_enc  # [B, T, N, H]
        }
