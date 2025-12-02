import os
import re
from pathlib import Path

import numpy as np
import scipy.io


def load_labels_from_SLabels(labels_path: str):
    """
    读取 SLabels.txt
    默认格式类似:  subject_id,label  或  单列 label
    """
    labels_arr = np.genfromtxt(labels_path,
                               encoding='utf-8',
                               delimiter=',',
                               skip_header=1)

    if labels_arr.ndim == 0:
        # 只有一个被试
        return [int(labels_arr)]
    elif labels_arr.ndim == 1:
        # 只有一列 label
        return [int(v) for v in labels_arr]
    else:
        # 多列，假定第 2 列是 label
        return [int(row[1]) for row in labels_arr]


def extract_numeric_id(path: Path) -> int:
    """
    从文件名里抽取开头的数字作为ID
    例如: '1_graphdata.mat' -> 1,  '10_graphdata.mat' -> 10
    """
    name = path.stem  # 去掉扩展名, 如 '1_graphdata'
    m = re.match(r"(\d+)", name)
    if not m:
        raise ValueError(f"无法从文件名中提取数字ID: {path.name}")
    return int(m.group(1))


def build_npz_from_mat(raw_dir: str,
                       out_path: str,
                       use_dyn_adj: bool = True):
    """
    把 raw_dir 下面所有形如 '1_graphdata.mat' 的文件 + SLabels.txt 转成 train.npz
    """
    raw_dir = Path(raw_dir)

    # ✅ 用数字ID排序，而不是简单 sorted()
    mat_files = sorted(raw_dir.glob("*.mat"), key=extract_numeric_id)

    labels_file = raw_dir / "SLabels.txt"
    if not labels_file.exists():
        raise FileNotFoundError(f"找不到标签文件: {labels_file}")

    labels_list = load_labels_from_SLabels(str(labels_file))
    if len(labels_list) != len(mat_files):
        print(f"[警告] 被试数({len(mat_files)}) 与标签数({len(labels_list)}) 不一致，"
              f"将按索引截断对齐。")
    S = min(len(mat_files), len(labels_list))

    x_static_list = []
    adj_list = []
    dyn_series_list = []
    dyn_adj_list = []
    y_list = []

    for idx, mat_path in enumerate(mat_files[:S]):
        mat = scipy.io.loadmat(mat_path)

        if "fc_tensor" not in mat or "node_feature_tensor" not in mat:
            print(f"[跳过] {mat_path.name} 中缺少 fc_tensor 或 node_feature_tensor")
            continue

        fc_tensor = mat["fc_tensor"].astype(np.float32)  # [N, N, 3]
        fc_tensor = np.nan_to_num(fc_tensor, nan=0.0, posinf=0.0, neginf=0.0)

        node_feat = mat["node_feature_tensor"].astype(np.float32)  # [N, F, 3]

        # 基本维度检查
        N, N2, L = fc_tensor.shape
        Nf, F, Lf = node_feat.shape
        assert N == N2, "fc_tensor 不是 N×N×L"
        assert Nf == N and Lf == L, "node_feature_tensor 维度与 fc_tensor 不一致"

        if L != 3:
            print(f"[跳过] {mat_path.name} 的图层数 L != 3 (L={L})")
            continue

        # ----- 静态图 adj: 三个窗口 FC 的平均 -----
        adj = fc_tensor.mean(axis=2).astype(np.float32)       # [N, N]

        # ----- 静态节点特征 x_static: 三个窗口节点特征平均 -----
        x_static = node_feat.mean(axis=2).astype(np.float32)  # [N, F]

        # ----- 动态序列 dyn_series: [3, N, F] -----
        dyn_series = np.transpose(node_feat, (2, 0, 1)).astype(np.float32)

        # ----- 动态邻接 dyn_adj: [3, N, N] -----
        if use_dyn_adj:
            dyn_adj = np.transpose(fc_tensor, (2, 0, 1)).astype(np.float32)
        else:
            dyn_adj = None

        # ----- missing_mask：当前假设没有缺失，全 0 -----
        if np.isnan(x_static).any() or np.isinf(x_static).any():
            print(f"[警告] {mat_path.name} 中 x_static 含 NaN/Inf，将替换为 0")
            x_static = np.nan_to_num(x_static, nan=0.0, posinf=0.0, neginf=0.0)

        # ----- 标签：第 idx 行 -----
        y = int(labels_list[idx])

        # ----- 加入列表 -----
        x_static_list.append(x_static)
        adj_list.append(adj)
        dyn_series_list.append(dyn_series)
        if use_dyn_adj:
            dyn_adj_list.append(dyn_adj)
        y_list.append(y)

        print(f"[OK] 处理 {mat_path.name} (ID={extract_numeric_id(mat_path)}), 标签={y}")

    # ---------- 堆叠 ----------
    x_static = np.stack(x_static_list, axis=0)        # [S, N, F_static]
    adj = np.stack(adj_list, axis=0)                  # [S, N, N]
    dyn_series = np.stack(dyn_series_list, axis=0)    # [S, T, N, F_dyn]
    y = np.array(y_list, dtype=np.int64)              # [S]

    missing_mask = np.zeros_like(x_static, dtype=np.float32)  # [S, N, F_static]

    print("x_static:", x_static.shape)
    print("missing_mask:", missing_mask.shape)
    print("adj:", adj.shape)
    print("dyn_series:", dyn_series.shape)
    print("y:", y.shape)

    save_dict = dict(
        x_static=x_static,
        missing_mask=missing_mask,
        adj=adj,
        dyn_series=dyn_series,
        y=y
    )
    if use_dyn_adj and len(dyn_adj_list) > 0:
        dyn_adj = np.stack(dyn_adj_list, axis=0)      # [S, T, N, N]
        save_dict["dyn_adj"] = dyn_adj
        print("dyn_adj:", dyn_adj.shape)

    np.savez(out_path, **save_dict)
    print(f"[完成] 已保存 npz 到 {out_path}")


if __name__ == "__main__":
    RAW_DIR = r"E:\Diffusion\Code\Raw"                # 里面是 1_graphdata.mat 等
    OUT_PATH = r"E:\Diffusion\Code\data\train.npz"

    build_npz_from_mat(RAW_DIR, OUT_PATH, use_dyn_adj=True)
