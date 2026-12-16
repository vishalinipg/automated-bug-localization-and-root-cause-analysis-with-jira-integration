"""BLAZE (IEEE TSE 2025) cross-language bug localization baseline runner."""
import hashlib
from typing import Dict, List
import numpy as np
import torch
import transformers.modeling_utils as _mu
from transformers import AutoModel, AutoTokenizer, PreTrainedModel
from transformers.pytorch_utils import Conv1D

if not hasattr(_mu, "Conv1D"):
    _mu.Conv1D = Conv1D
if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
    PreTrainedModel.all_tied_weights_keys = {}
if not hasattr(PreTrainedModel, "get_head_mask"):
    def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is not None:
            return head_mask
        return [None] * num_hidden_layers
    PreTrainedModel.get_head_mask = _get_head_mask

from src.common.schema import CodeChunk


class BlazeEmbedder:
    """Runs public bug-localization/BLAZE model (CodeSage-small fine-tuned) on GPU/CPU with window caching."""

    def __init__(self, model_id: str = "bug-localization/BLAZE", max_length: int = 256):
        self.model_id = model_id
        self.max_length = max_length
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        if self.device == "cuda":
            self.model = self.model.half()
        self.model = self.model.to(self.device)
        self.model.eval()
        self._cache: Dict[str, np.ndarray] = {}

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        embs = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:2000] if t else " " for t in texts[i : i + batch_size]]
            toks = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**toks)
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                vec = out.pooler_output
            else:
                mask = toks["attention_mask"].unsqueeze(-1).float()
                vec = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vec = torch.nn.functional.normalize(vec.float(), p=2, dim=-1)
            embs.append(vec.cpu().numpy())
        return np.vstack(embs) if embs else np.zeros((0, 1), dtype=np.float32)

    def rank_chunks(self, query_text: str, chunks: List[CodeChunk]) -> List[float]:
        """Dynamic chunking (max cosine over sliding file windows) with cached embeddings."""
        if not chunks:
            return []
        q_vec = self.encode([query_text], batch_size=1)[0]

        window_hashes: List[str] = []
        owner_idx: List[int] = []
        missing_texts: List[str] = []
        missing_hashes: List[str] = []
        seen_missing = set()

        for idx, ch in enumerate(chunks):
            txt = ch.text or ch.file_path
            windows = [f"{ch.file_path}\n{txt}"] if len(txt) <= 1800 else [
                f"{ch.file_path}\n{txt[off:off+1800]}" for off in range(0, min(len(txt), 3600), 1500)
            ]
            for w in windows:
                h = hashlib.md5(w.encode("utf-8", errors="ignore")).hexdigest()
                window_hashes.append(h)
                owner_idx.append(idx)
                if h not in self._cache and h not in seen_missing:
                    seen_missing.add(h)
                    missing_hashes.append(h)
                    missing_texts.append(w)

        if missing_texts:
            new_vecs = self.encode(missing_texts, batch_size=32)
            for h, v in zip(missing_hashes, new_vecs):
                self._cache[h] = v

        c_vecs = np.vstack([self._cache[h] for h in window_hashes])
        sims = c_vecs @ q_vec
        scores = [-1e9] * len(chunks)
        for oi, sim in zip(owner_idx, sims):
            if float(sim) > scores[oi]:
                scores[oi] = float(sim)
        return scores
