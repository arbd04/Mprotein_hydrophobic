import torch
import h5py
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

## h5py로 저장한 Dataset을 불러오는 Custom Dataset Library
## ACC를 key로 embedding(input/x)과 label(target/y)을 불러옴
# embedding: h5py로 저장한 embedding 파일 경로 / {acc: embedding}.h5
# dataset: dataset 경로 / *.csv
# h5py 파일 핸들: getitem에서 열고 close로 닫음 → worker 각각이 핸들을 열도록 함


class h5py_Dataset(Dataset):
    def __init__(self, embedding, dataset, partition_except: int, sample=False):
        self.h5_file = None
        self.embedding = embedding
        df = pd.read_csv(dataset)
        if sample:
            df = df.head(10)
        self.df = df.loc[df["Partition"] != partition_except].reset_index(drop=True)
        self.keys = self.df["ACC"].tolist()
        self.labels = torch.tensor(
            self.df[["Peripheral", "Transmembrane", "LipidAnchor", "Soluble"]].to_numpy(
                dtype=np.float32
            )
        )

    def close(self):
        if self.h5_file is not None:
            self.h5_file.close()
            self.h5_file = None

    def __del__(self):
        self.close()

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


def padding_collate_fn(batch):
    embeddings = [item[0] for item in batch]
    y = [item[1] for item in batch]
    # 미니배치(w. 패딩) & 마스크 생성
    x = pad_sequence(embeddings, batch_first=True, padding_value=0.0)
    mask = (x.abs().sum(dim=-1) != 0).float()
    y = torch.stack(y)
    return x, y, mask