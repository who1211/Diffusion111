# Code/models/model.py
from typing import Dict
# 闭环 MDD-GNN 总模型
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import BrainBatch
from .encoder import GNNEncoder
from .gadm import GADM
from .stgnn_transformer import STGNNTransformer


class MDDGNNClosedLoop(nn.Module):
    """
    整体闭环模型：
    GNNEncoder -> GADM (diffusion prior) -> STGNNTransformer -> 四个损失
    """

    def __init__(self,
                 node_num: int,
                 feat_static_dim: int,
                 feat_dyn_dim: int,
                 num_classes: int = 2,
                 cond_dim: int = 128,
                 enc_hidden: int = 128,
                 st_hidden: int = 128,
                 dyn_len_prior: int = 10,
                 diffusion_steps: int = 1000):
        super().__init__()
        self.node_num = node_num
        self.feat_static_dim = feat_static_dim

        # 1) GNN encoder
        self.encoder = GNNEncoder(
            in_dim=feat_static_dim,
            hidden_dim=enc_hidden,
            out_dim=cond_dim
        )

        # 2) GADM (diffusion prior)
        self.gadm = GADM(
            cond_dim=cond_dim,
            node_num=node_num,
            feat_static_dim=feat_static_dim,
            dyn_len_prior=dyn_len_prior,
            diffusion_steps=diffusion_steps
        )

        # 3) ST-GNN (transformer)
        self.stgnn = STGNNTransformer(
            dyn_in_dim=feat_dyn_dim,
            hidden_dim=st_hidden,
            num_classes=num_classes,
            node_num=node_num
        )

    def forward(self, batch: BrainBatch):
        # -------- 1. 条件编码 --------
        e_cond, node_embed = self.encoder(
            x_known=batch.x_known,
            adj=batch.adj,
            missing_mask=batch.missing_mask
        )

        # -------- 2. GADM: 先验 + 补全 + diffusion loss --------
        gadm_out, gadm_losses = self.gadm(
            e_cond=e_cond,
            adj_real=batch.adj,
            x_full=batch.x_full,
            missing_mask=batch.missing_mask,
            dyn_adj_real=batch.dyn_adj
        )

        # -------- 3. ST-GNN: 动态分析 --------
        st_out = self.stgnn(
            dyn_series=batch.dyn_series,
            A_prior=gadm_out["A_prior"],
            G_prior=gadm_out["G_prior"]
        )

        out = {
            "logits": st_out["logits"],
            "G_ST": st_out["G_ST"],
            "A_prior": gadm_out["A_prior"],
            "A_synth": gadm_out["A_synth"],
            "x_missing_pred": gadm_out["x_missing_pred"],
            "G_prior": gadm_out["G_prior"],
            "E_cond": e_cond,
            "H_time": st_out["H_time"],
        }
        return out, gadm_losses


def compute_losses(batch: BrainBatch,
                   out: Dict[str, torch.Tensor],
                   gadm_losses: Dict[str, torch.Tensor],
                   lambda_rec: float = 1.0,
                   lambda_imp: float = 1.0,
                   lambda_prior: float = 1.0) -> Dict[str, torch.Tensor]:
    """
    按照你论文里的四个损失项计算:
      1) L_diagnosis
      2) L_reconstruction  (这里用 GADM 中的 loss_adj + loss_dyn)
      3) L_imputation      (GADM 中的 loss_feat)
      4) L_prior           (G_ST vs G_prior)
    """
    losses: Dict[str, torch.Tensor] = {}

    # 1) 诊断损失
    losses["L_diagnosis"] = F.cross_entropy(out["logits"], batch.y)

    # 2) 重构损失（静态邻接 + 动态邻接 prior）
    losses["L_reconstruction"] = gadm_losses["loss_adj"] + gadm_losses["loss_dyn"]

    # 3) 补全损失
    losses["L_imputation"] = gadm_losses["loss_feat"]

    # 4) 先验一致性损失 (ST-GNN 隐式动态图 vs G_prior)
    G_ST = out["G_ST"]            # [B, T_st, N, N]
    G_prior = out["G_prior"]      # [B, T_prior, N, N]
    T_st = G_ST.size(1)
    T_pr = G_prior.size(1)
    T_min = min(T_st, T_pr)
    losses["L_prior"] = torch.mean((G_ST[:, :T_min] - G_prior[:, :T_min]) ** 2)

    total = (losses["L_diagnosis"]
             + lambda_rec * losses["L_reconstruction"]
             + lambda_imp * losses["L_imputation"]
             + lambda_prior * losses["L_prior"])
    losses["L_total"] = total
    return losses
