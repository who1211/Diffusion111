import torch

from Code.config import ModelConfig, TrainConfig
from Code.data.dataset import create_dataloader
from Code.models.model import MDDGNNClosedLoop, compute_losses
from Code.train.utils import move_batch_to_device, set_seed


def main():
    set_seed(42)

    npz_path = r"E:\Diffusion\Code\data\debug_8.npz"

    # 建一个小 loader
    loader = create_dataloader(
        npz_path,
        batch_size=2,
        shuffle=False,
        use_dyn_adj=True   # 如果 debug_8.npz 里有 dyn_adj
    )

    batch = next(iter(loader))  # 取第一个 batch

    # 配置（和 train_closed_loop 里保持一致）
    node_num = batch.adj.shape[1]
    feat_static_dim = batch.x_full.shape[2]
    feat_dyn_dim = batch.dyn_series.shape[-1]

    mcfg = ModelConfig(
        node_num=node_num,
        feat_static_dim=feat_static_dim,
        feat_dyn_dim=feat_dyn_dim,
        num_classes=2
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model = MDDGNNClosedLoop(
        node_num=mcfg.node_num,
        feat_static_dim=mcfg.feat_static_dim,
        feat_dyn_dim=mcfg.feat_dyn_dim,
        num_classes=mcfg.num_classes,
        cond_dim=mcfg.cond_dim,
        enc_hidden=mcfg.enc_hidden,
        st_hidden=mcfg.st_hidden,
        dyn_len_prior=mcfg.dyn_len_prior,
        diffusion_steps=mcfg.diffusion_steps
    ).to(device)

    batch = move_batch_to_device(batch, device)

    # 前向一次
    model.train()
    out, gadm_losses = model(batch)
    losses = compute_losses(batch, out, gadm_losses)

    print("logits:", out["logits"].shape)
    for k, v in losses.items():
        print(k, v.item(), "finite=", torch.isfinite(v).item())

    # 反向一次，确认梯度正常
    total_loss = losses["L_total"]
    total_loss.backward()
    grad_finite = True
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            print("[梯度NaN/Inf]", name)
            grad_finite = False
            break

    print("梯度是否全部正常:", grad_finite)


if __name__ == "__main__":
    main()
