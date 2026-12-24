from torch.utils.data import DataLoader
from mprotein.embeddings.embeddings_load import h5py_Dataset
from mprotein.embeddings.embeddings_load import padding_collate_fn
from omegaconf import OmegaConf

cfg = OmegaConf.load("configs/config_omegaconf.yaml")

if __name__ == "__main__":
    ds = h5py_Dataset(
        embedding=cfg.paths.embedding_sample,
        dataset=cfg.paths.dataset_raw,
        partition_except=0,
        sample=True,
    )

    # Sample
    print("Dataset length:", len(ds))
    x, y = ds[0]
    print("x:", x.shape, x.dtype, x)
    print("y:", y.shape, y.dtype, y)
    ds.close()

    # DataLoader
    loader = DataLoader(
        ds, shuffle=True, num_workers=4, batch_size=2, collate_fn=padding_collate_fn
    )
    batch_x, batch_y, mask_x = next(iter(loader))
    print("batch x:", batch_x.shape, batch_x.dtype, batch_x[0], batch_x[1])
    print("batch y:", batch_y.shape, batch_y.dtype, batch_y)
