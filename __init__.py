from Code.data.dataset import create_dataloader

loader = create_dataloader(
    r"E:\Diffusion\Code\data\train.npz",
    batch_size=4,
    shuffle=False,
    use_dyn_adj=True
)

batch = next(iter(loader))
print("adj has NaN:", batch.adj.isnan().any())
print("dyn_adj has NaN:", batch.dyn_adj.isnan().any() if batch.dyn_adj is not None else False)
print("x_static has NaN:", batch.x_full.isnan().any())
