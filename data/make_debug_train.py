import numpy as np
import os

SRC = r"E:\Diffusion\Code\data\train.npz"      # 原始完整数据
DST = r"E:\Diffusion\Code\data\debug_8.npz"    # 小数据集（前8个被试）

data = np.load(SRC)

# 取前 S 个被试，比如 8 个，防止总样本太少你可以改成 4
S = min(8, data["x_static"].shape[0])

debug_dict = {}
for k in data.files:
    arr = data[k]
    if arr.ndim == 3:
        # x_static: [S,N,F]
        debug_dict[k] = arr[:S]
    elif arr.ndim == 4:
        # dyn_series / dyn_adj: [S,T,N,N] or [S,T,N,F]
        debug_dict[k] = arr[:S]
    elif arr.ndim == 1:
        # y: [S]
        debug_dict[k] = arr[:S]
    else:
        debug_dict[k] = arr  # 其他保持不变

print("debug shapes:")
for k, v in debug_dict.items():
    print(k, v.shape)

np.savez(DST, **debug_dict)
print("saved debug npz to:", DST)
