# Code/train/utils.py
import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


import os, sys

# 把 Code 这一层加入 sys.path，方便直接跑脚本
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def move_batch_to_device(batch, device):
    from data.dataset import BrainBatch
    return BrainBatch(
        x_known=batch.x_known.to(device),
        x_full=batch.x_full.to(device),
        missing_mask=batch.missing_mask.to(device),
        adj=batch.adj.to(device),
        dyn_series=batch.dyn_series.to(device),
        y=batch.y.to(device),
        dyn_adj=batch.dyn_adj.to(device) if batch.dyn_adj is not None else None
    )
