import json
from pathlib import Path
import numpy as np
import torch
from src.models.bilstm import BiLSTMAttentionPool, encode_texts


def load_bilstm(model_dir, device="auto"):
    p = Path(model_dir)
    ck = torch.load(p / "bilstm_model.pt", map_location="cpu", weights_only=False)
    vocab = json.loads((p / "vocab.json").read_text())
    c = ck["model_config"]
    model = BiLSTMAttentionPool(
        c["vocab_size"],
        c["embedding_dim"],
        c["hidden_dim"],
        c["dropout"],
        c.get("pad_idx", 0),
    )
    model.load_state_dict(ck["state_dict"])
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else (
                "mps"
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                else "cpu"
            )
        )
    d = torch.device(device)
    model.to(d).eval()
    return model, vocab, c, d


def predict_texts(texts, model, vocab, max_length, device, batch_size=256):
    x = encode_texts([str(t) for t in texts], vocab, max_length)
    probs = []
    with torch.inference_mode():
        for i in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[i : i + batch_size].astype(np.int64)).to(device)
            probs.extend(torch.softmax(model(xb), 1)[:, 1].cpu().numpy())
    p = np.asarray(probs)
    return (p >= 0.5).astype(int), p
