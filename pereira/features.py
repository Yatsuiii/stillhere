"""Sentence features for the ten models in PREREG.md section 2. Each sentence is run alone (section 3). Cached to .npy."""
import os
import numpy as np

TRAINED = ["gpt2", "gpt2-medium", "gpt2-large", "distilgpt2", "roberta-base", "roberta-large", "bert-base-uncased"]
CONTROLS = ["gpt2-untrained", "static-wte", "word-count"]
MODELS = TRAINED + CONTROLS


def extract(name, sentences, device="cuda"):
    """Returns float32 array [n_layers, n_sentences, dim]."""
    if name == "word-count":
        return np.array([[len(s.split())] for s in sentences], dtype=np.float32)[None]
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    base = "gpt2" if name in ("gpt2-untrained", "static-wte") else name
    tok = AutoTokenizer.from_pretrained(base)
    if name == "gpt2-untrained":
        torch.manual_seed(0)
        model = AutoModel.from_config(AutoConfig.from_pretrained("gpt2"))
    else:
        model = AutoModel.from_pretrained(base)
    model.eval().to(device)
    causal = name.startswith(("gpt2", "distilgpt2", "static")) 
    out = []
    with torch.no_grad():
        for s in sentences:
            enc = tok(s, return_tensors="pt").to(device)
            if name == "static-wte":
                out.append(model.wte(enc["input_ids"]).mean(1)[None].float().cpu().numpy()[0]); continue
            hs = model(**enc, output_hidden_states=True).hidden_states
            if causal:
                out.append(torch.stack([h[0, -1] for h in hs]).float().cpu().numpy())           # [L, D] last token
            else:
                out.append(torch.stack([h[0, 1:-1].mean(0) for h in hs]).float().cpu().numpy())  # mean over non-special tokens
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    arr = np.stack(out, axis=1).astype(np.float32)        # [L, N, D]
    return arr


def cached(name, sentences, cache_dir, device="cuda"):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{name}.npy")
    key = os.path.join(cache_dir, f"{name}.sentences.txt")
    sig = "\n".join(sentences)
    if os.path.exists(path) and os.path.exists(key) and open(key).read() == sig:
        return np.load(path)
    arr = extract(name, sentences, device)
    np.save(path, arr); open(key, "w").write(sig)
    return arr
