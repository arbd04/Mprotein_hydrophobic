import torch


def embeddings_extract(sequence, model, tokenizer, device="cpu"):
    X_tokenized = tokenizer(
        sequence,
        padding=True,
        return_tensors="pt",
    )
    # attention_mask = X_tokenized["attention_mask"]
    X_tokenized = X_tokenized.to(device)
    with torch.inference_mode():
        output = model(**X_tokenized, output_hidden_states=True)
    X_embeddings = output.hidden_states[-1].squeeze(0)[1:-1].half().cpu()
    # attention_mask = attention_mask.cpu()
    return X_embeddings  # , attention_mask