import torch
import tqdm
import h5py
import pandas as pd
from omegaconf import OmegaConf
from esm.models.esmc import EsmcForMaskedLM, EsmcTokenizer
from mprotein.embeddings.embeddings_extract import embeddings_extract

# Omegaconf 라이브러리를 통해 설정값에 접근하기 쉬워짐
cfg = OmegaConf.load("configs/config_v3_omegaconf.yaml")

# 기본 설정값 정의: cpu/gpu, 사용할 pretrained model, tokenizer
# protein의 representation이 목적이였기 때문에 ESMC를 사용
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PRETRAINED = EsmcForMaskedLM.from_pretrained("biohub/ESMC-300M").to(DEVICE).eval()
TOKENIZER = EsmcTokenizer()

# Sample로 위에서부터 10개의 값만 사용해서 진행
df_raw = pd.read_csv(cfg.paths.dataset_raw)
df = df_raw.copy()
df = df.head(10)

# h5py를 통해 저장
# (acc, sequence) → {acc: embedding}
with h5py.File(cfg.paths.embedding_sample, "w") as f:
    for acc, seq in tqdm.tqdm(zip(df["ACC"], df["Sequence"]), total=len(df)):
        if acc in f:
            continue
        f.create_dataset(
            acc,
            data=embeddings_extract(seq, MODEL_PRETRAINED, TOKENIZER, DEVICE),
        )
