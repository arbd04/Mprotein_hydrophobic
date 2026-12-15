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