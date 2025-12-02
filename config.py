# Code/config.py
from dataclasses import dataclass


# 模型 & 训练配置
@dataclass
class ModelConfig:
    node_num: int  # ROI 数 N
    feat_static_dim: int  # 静态特征维度 F_static
    feat_dyn_dim: int  # 动态特征维度 F_dyn
    num_classes: int = 2

    cond_dim: int = 128  # GADM 条件编码维度
    enc_hidden: int = 128  # GNN encoder 隐藏层
    st_hidden: int = 128  # ST-GNN hidden
    dyn_len_prior: int = 10  # G_prior 序列长度
    diffusion_steps: int = 1000  # DDPM 步数
''' 
debug_8测试用的
   cond_dim: int = 32  # GADM 条件编码维度
    enc_hidden: int = 32  # GNN encoder 隐藏层
    st_hidden: int = 32  # ST-GNN hidden
    dyn_len_prior: int = 3  # G_prior 序列长度
    diffusion_steps: int = 50  # DDPM 步数'''

@dataclass
class TrainConfig:
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-5

    epochs_pretrain_gadm: int = 50
    epochs_pretrain_stgnn: int = 50
    epochs_joint: int = 100
    '''
        # debug_8测试用的
        epochs_pretrain_gadm: int = 2
        epochs_pretrain_stgnn: int = 2
        epochs_joint: int = 2
    '''

    lambda_rec: float = 1.0  # L_reconstruction 系数
    lambda_imp: float = 1.0  # L_imputation 系数
    lambda_prior: float = 1.0  # L_prior 系数

    device: str = "cuda"
