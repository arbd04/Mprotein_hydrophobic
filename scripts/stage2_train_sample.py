import h5py
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from mprotein.embeddings.embeddings_load_sample import h5py_Dataset

cfg = OmegaConf.load("configs/config_v3_omegaconf.yaml")

with h5py.File("data/embeddings/embedding_sample.h5", "r") as f:
    print(f["A0A0B4J1F4"].shape)
# ['A0A0B4J1F4', 'A0A0G2JV04', 'A0A0G2JXT6', 'A0A0G2K2P5', 'A0A0L7KF24', 'A0A396JG59', 'A0A509AIU5', 'A0A509AKL0', 'A0A509AQ68', 'A0A5K1K8H0'] 가 출력됨


if __name__ == "__main__":
    ds = h5py_Dataset(
        embedding=cfg.paths.embedding_sample,
        dataset=cfg.paths.dataset_raw,
        partition_except=0,
    )

    # 2. 길이 및 단일 샘플 확인
    print("Dataset 길이:", len(ds))
    x, y = ds[0]
    print("단일 샘플 x:", x.shape, x.dtype)
    print("단일 샘플 y:", y.shape, y.dtype, y)

    # 3. DataLoader 배치 동작 확인
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=2)
    batch_x, batch_y = next(iter(loader))
    print("배치 x:", batch_x.shape)
    print("배치 y:", batch_y.shape)
