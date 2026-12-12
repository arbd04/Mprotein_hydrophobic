# 연습용으로 h5py 라이브러리 사용법을 익히는 중

import h5py
from omegaconf import OmegaConf
from mprotein.embeddings.embeddings_load_sample import h5py_Dataset

cfg = OmegaConf.load("configs/config_v3_omegaconf.yaml")

# with h5py.File('data/embeddings/embeddings_sample.h5', 'r') as f:
#     print(list(f.keys()))
# ['A0A0B4J1F4', 'A0A0G2JV04', 'A0A0G2JXT6', 'A0A0G2K2P5', 'A0A0L7KF24', 'A0A396JG59', 'A0A509AIU5', 'A0A509AKL0', 'A0A509AQ68', 'A0A5K1K8H0'] 가 출력됨

from torch.utils.data import DataLoader
