import torch
import h5py
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

# h5py로 저장한 Dataset을 불러오는 Custom Dataset Library 정의하기

class h5py_Dataset(Dataset):
    def __init__(self, embedding, dataset, partition_except: int):
        self.h5_file = None
        self.embedding = embedding
        df = pd.read_csv(dataset)
        df = df.head(10)
        self.df = df.loc[df["Partition"] != partition_except].reset_index(drop=True)
        self.keys = self.df["ACC"].tolist()
        self.labels = torch.tensor(
            self.df[["Peripheral", "Transmembrane", "LipidAnchor", "Soluble"]].to_numpy(
                dtype=np.float32
            )
        )

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.embedding, "r")
        key_acc = self.keys[idx]
        x = torch.tensor(self.h5_file[key_acc][:], dtype=torch.float32)
        y = self.labels[idx]
        return x, y

    def __getstate__(self):
        state = self.__dict__.copy()
        state["h5_file"] = None
        return state


# if __name__ == "__main__":
#     from torch.utils.data import DataLoader
#     from omegaconf import OmegaConf

#     cfg = OmegaConf.load("configs/config_v3_omegaconf.yaml")

#     # 1. Dataset 생성 (경로와 제외할 partition 번호는 실제 값으로)
#     ds = h5py_Dataset(
#         embedding=cfg.paths.embedding_sample,
#         dataset=cfg.paths.dataset_raw,
#         partition_except=0,
#     )

#     # 2. 길이 및 단일 샘플 확인
#     print("Dataset 길이:", len(ds))
#     x, y = ds[0]
#     print("단일 샘플 x:", x.shape, x.dtype)
#     print("단일 샘플 y:", y.shape, y.dtype, y)

#     # 3. DataLoader 배치 동작 확인
#     loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=1)
#     batch_x, batch_y = next(iter(loader))
#     print("배치 x:", batch_x.shape)
#     print("배치 y:", batch_y.shape)
