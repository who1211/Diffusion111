# Code/data/dataset.py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from typing import Optional


@dataclass
class BrainBatch:
    """
    训练时模型接收的 batch 结构
    """
    x_known: torch.Tensor      # [B, N, F_static] 缺失位置已置 0
    x_full: torch.Tensor       # [B, N, F_static] 真值，用于 imputation loss
    missing_mask: torch.Tensor # [B, N, F_static] 1=missing, 0=observed

    adj: torch.Tensor          # [B, N, N] 真实静态图
    dyn_series: torch.Tensor   # [B, T, N, F_dyn]
    y: torch.Tensor            # [B]

    dyn_adj: Optional[torch.Tensor] = None  # [B, T_prior, N, N] 可选


class BrainGraphDataset(Dataset):
    """
    从 npz 加载数据的 Dataset。
    你可以根据自己的存储格式做修改。
    """

    def __init__(self, npz_path: str, use_dyn_adj: bool = False):
        super().__init__()
        data = np.load(npz_path)

        self.x_static = data["x_static"]      # [S, N, F_static]
        self.missing_mask = data["missing_mask"]  # [S, N, F_static]
        self.adj = data["adj"]                # [S, N, N]
        self.dyn_series = data["dyn_series"]  # [S, T, N, F_dyn]
        self.y = data["y"]                    # [S]

        self.use_dyn_adj = use_dyn_adj and ("dyn_adj" in data)
        self.dyn_adj = data["dyn_adj"] if self.use_dyn_adj else None

    def __len__(self):
        return self.x_static.shape[0]

    def __getitem__(self, idx):
        x_static = torch.from_numpy(self.x_static[idx]).float()         # [N, F_static]
        missing_mask = torch.from_numpy(self.missing_mask[idx]).float() # [N, F_static]
        adj = torch.from_numpy(self.adj[idx]).float()                   # [N, N]
        dyn_series = torch.from_numpy(self.dyn_series[idx]).float()     # [T, N, F_dyn]
        y = torch.tensor(self.y[idx]).long()

        dyn_adj = None
        if self.use_dyn_adj:
            dyn_adj = torch.from_numpy(self.dyn_adj[idx]).float()       # [T_prior, N, N]

        sample = {
            "x_static": x_static,
            "missing_mask": missing_mask,
            "adj": adj,
            "dyn_series": dyn_series,
            "y": y,
            "dyn_adj": dyn_adj
        }
        return sample


def collate_fn(batch_list):
    """
    把单个样本 list 拼成 BrainBatch。
    """
    x_static = torch.stack([b["x_static"] for b in batch_list], dim=0)        # [B, N, F_static]
    missing_mask = torch.stack([b["missing_mask"] for b in batch_list], dim=0)
    adj = torch.stack([b["adj"] for b in batch_list], dim=0)                  # [B, N, N]
    dyn_series = torch.stack([b["dyn_series"] for b in batch_list], dim=0)    # [B, T, N, F_dyn]
    y = torch.stack([b["y"] for b in batch_list], dim=0)                      # [B]

    # 已知特征：缺失位置置 0
    x_known = x_static * (1.0 - missing_mask)

    # dyn_adj 可能为 None
    if batch_list[0]["dyn_adj"] is not None:
        dyn_adj = torch.stack([b["dyn_adj"] for b in batch_list], dim=0)      # [B, T_prior, N, N]
    else:
        dyn_adj = None

    return BrainBatch(
        x_known=x_known,
        x_full=x_static,
        missing_mask=missing_mask,
        adj=adj,
        dyn_series=dyn_series,
        y=y,
        dyn_adj=dyn_adj
    )


def create_dataloader(npz_path: str,
                      batch_size: int,
                      shuffle: bool = True,
                      use_dyn_adj: bool = False,
                      num_workers: int = 0) -> DataLoader:
    dataset = BrainGraphDataset(npz_path, use_dyn_adj=use_dyn_adj)
    loader = DataLoader(dataset,
                        batch_size=batch_size,
                        shuffle=shuffle,
                        num_workers=num_workers,
                        collate_fn=collate_fn)
    return loader


'''
按 dataset.py 里的说明，生成一个 train.npz，例如：
np.savez("train.npz",
         x_static=x_static_array,          # [S, N, F_static] 这里 S = num_subj被试患者数量，N 是 ROI 数，T 是时间窗个数。
         missing_mask=missing_mask_array,  # [S, N, F_static] 1 = 缺失，0 = 有值
         adj=adj_array,                    # [S, N, N]
         dyn_series=dyn_series_array,      # [S, T, N, F_dyn]
         y=label_array) int 标签
         
         你现在手里基本上是“每个被试一份数据”——比如某个被试有：
         
         x_static_i：[N, F_static]
         adj_i：[N, N]
         dyn_series_i：[T, N, F_dyn]
         label_i：标量
         x_static_list   # 长度 S，每个元素 [N, F_static]
        adj_list        # 长度 S，每个元素 [N, N]
        dyn_series_list # 长度 S，每个元素 [T, N, F_dyn]
        label_list      # 长度 S，每个元素 标量 or int

'''
