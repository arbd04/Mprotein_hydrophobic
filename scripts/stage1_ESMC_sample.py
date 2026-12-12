import os
import torch
import tqdm
import h5py
import pandas as pd
from omegaconf import OmegaConf
from esm.models.esmc import EsmcForMaskedLM, EsmcTokenizer
from mprotein.embeddings.embeddings_extract import embeddings_extract

cfg = OmegaConf.load("configs/config_v3_omegaconf.yaml")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PRETRAINED = EsmcForMaskedLM.from_pretrained("biohub/ESMC-300M").to(DEVICE).eval()
TOKENIZER = EsmcTokenizer()

df_raw = pd.read_csv(cfg.paths.dataset_raw)
df = df_raw.copy()
df = df.head(10)

with h5py.File(cfg.paths.embedding_sample, "w") as f:
    for acc, seq in tqdm.tqdm(zip(df["ACC"], df["Sequence"]), total=len(df)):
        if acc in f:
            continue
        f.create_dataset(
            acc,
            data=embeddings_extract(seq, MODEL_PRETRAINED, TOKENIZER, DEVICE),
        )
