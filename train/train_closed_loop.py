# Code/train/train_closed_loop.py
import os
import argparse

import torch
from torch import optim

# 使包内相对导入可用
from Code.config import ModelConfig, TrainConfig
from Code.data.dataset import create_dataloader
from Code.models.model import MDDGNNClosedLoop, compute_losses
from train.utils import set_seed, move_batch_to_device, count_parameters


def pretrain_gadm(model, dataloader, cfg_train: TrainConfig, device: str):
    model.train()
    optimizer = optim.Adam(
        list(model.encoder.parameters()) + list(model.gadm.parameters()),
        lr=cfg_train.lr,
        weight_decay=cfg_train.weight_decay
    )
    for ep in range(cfg_train.epochs_pretrain_gadm):
        total_loss = 0.0
        for batch in dataloader:
            batch = move_batch_to_device(batch, device)
            out, gadm_losses = model(batch)
            # 只优化 GADM 相关 loss: reconstruction + imputation
            loss = gadm_losses["loss_adj"] + gadm_losses["loss_feat"] + gadm_losses["loss_dyn"]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.y.size(0)
        avg_loss = total_loss / len(dataloader.dataset)
        print(f"[GADM pretrain] Epoch {ep+1}/{cfg_train.epochs_pretrain_gadm}, "
              f"loss={avg_loss:.4f}")


def pretrain_stgnn(model, dataloader, cfg_train: TrainConfig, device: str):
    model.train()
    optimizer = optim.Adam(
        list(model.encoder.parameters()) + list(model.stgnn.parameters()),
        lr=cfg_train.lr,
        weight_decay=cfg_train.weight_decay
    )
    for ep in range(cfg_train.epochs_pretrain_stgnn):
        total_loss = 0.0
        correct = 0
        total = 0
        for batch in dataloader:
            batch = move_batch_to_device(batch, device)
            # 可以不使用 GADM 先验，只用真实 adj（但这里 forward 里仍会跑一遍 GADM）
            out, gadm_losses = model(batch)
            logits = out["logits"]
            loss = torch.nn.functional.cross_entropy(logits, batch.y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.y.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)
        avg_loss = total_loss / len(dataloader.dataset)
        acc = correct / total
        print(f"[ST-GNN pretrain] Epoch {ep+1}/{cfg_train.epochs_pretrain_stgnn}, "
              f"loss={avg_loss:.4f}, acc={acc:.4f}")


def joint_train(model, dataloader, cfg_train: TrainConfig, device: str):
    model.train()
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg_train.lr,
        weight_decay=cfg_train.weight_decay
    )
    for ep in range(cfg_train.epochs_joint):
        total_loss = 0.0
        correct = 0
        total = 0
        for batch in dataloader:
            batch = move_batch_to_device(batch, device)
            out, gadm_losses = model(batch)
            losses = compute_losses(
                batch, out, gadm_losses,
                lambda_rec=cfg_train.lambda_rec,
                lambda_imp=cfg_train.lambda_imp,
                lambda_prior=cfg_train.lambda_prior
            )

            optimizer.zero_grad()
            losses["L_total"].backward()
            optimizer.step()

            total_loss += losses["L_total"].item() * batch.y.size(0)
            pred = out["logits"].argmax(dim=1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)

        avg_loss = total_loss / len(dataloader.dataset)
        acc = correct / total
        print(f"[Joint] Epoch {ep+1}/{cfg_train.epochs_joint}, "
              f"loss={avg_loss:.4f}, acc={acc:.4f}")


def main():
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--data", type=str, required=True, help="path to npz file")
    # parser.add_argument("--node_num", type=int, required=True)
    # parser.add_argument("--feat_static_dim", type=int, required=True)
    # parser.add_argument("--feat_dyn_dim", type=int, required=True)
    # parser.add_argument("--num_classes", type=int, default=2)
    # parser.add_argument("--batch_size", type=int, default=8)
    # parser.add_argument("--device", type=str, default="cuda")
    # args = parser.parse_args()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str,
                        default=r"E:\Diffusion\Code\data\train.npz",
                        help="path to npz file")
    parser.add_argument("--node_num", type=int, default=116)
    parser.add_argument("--feat_static_dim", type=int, default=5)
    parser.add_argument("--feat_dyn_dim", type=int, default=5)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    set_seed(42)

    # 配置
    mcfg = ModelConfig(
        node_num=args.node_num,
        feat_static_dim=args.feat_static_dim,
        feat_dyn_dim=args.feat_dyn_dim,
        num_classes=args.num_classes
    )
    tcfg = TrainConfig(
        batch_size=args.batch_size,
        device=args.device
    )

    # DataLoader
    loader = create_dataloader(args.data,
                               batch_size=tcfg.batch_size,
                               shuffle=True,
                               use_dyn_adj=False)

    # 模型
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
    ).to(tcfg.device)

    print(f"Total trainable params: {count_parameters(model) / 1e6:.3f}M")

    print("=== Stage 1: Pretrain GADM ===")
    pretrain_gadm(model, loader, tcfg, tcfg.device)

    print("=== Stage 2: Pretrain ST-GNN ===")
    pretrain_stgnn(model, loader, tcfg, tcfg.device)

    print("=== Stage 3: Joint closed-loop training ===")
    joint_train(model, loader, tcfg, tcfg.device)


if __name__ == "__main__":
    main()



# 运行 这句代码 python -m Code.train.train_closed_loop