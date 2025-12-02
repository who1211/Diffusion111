# Code/models/encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class GNNEncoder(nn.Module):
    """
    简单的图编码器：用一层 GraphConv (A_norm X W) + MLP，
    输出节点级嵌入和图级条件向量 E_cond。
    """

    def __init__(self,
                 in_dim: int,
                 hidden_dim: int,
                 out_dim: int):
        super().__init__()
        self.fc_gcn = nn.Linear(in_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, out_dim)

    def forward(self,
                x_known: torch.Tensor,
                adj: torch.Tensor,
                missing_mask: torch.Tensor):
        """
        x_known: [B, N, F] (缺失位置已置 0)
        adj:     [B, N, N]
        missing_mask: [B, N, F] (1=missing, 0=observed)，这里仅做参考，可用于后续扩展。
        """
        B, N, feat_dim = x_known.shape
        device = x_known.device

        # 简单归一化邻接 (加自环)
        I = torch.eye(N, device=device).unsqueeze(0).expand(B, -1, -1)
        A_tilde = adj + I
        D = A_tilde.sum(dim=-1, keepdim=True)  # [B, N, 1]
        A_norm = A_tilde / (D + 1e-6)

        h = torch.bmm(A_norm, x_known)          # [B, N, F]
        h = F.relu(self.fc_gcn(h))              # [B, N, H]
        node_embed = h
        e_cond = self.fc_out(h).mean(dim=1)     # [B, out_dim]
        return e_cond, node_embed
