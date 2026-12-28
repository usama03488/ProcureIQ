"""Compare what names mean, with a small sentence model (all-MiniLM-L6-v2, Apache 2.0 licence)."""
import torch
from transformers import AutoModel, AutoTokenizer

from ..config import PRETRAINED_DIR

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class MeaningEncoder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, cache_dir=PRETRAINED_DIR)
        self.model = AutoModel.from_pretrained(MODEL, cache_dir=PRETRAINED_DIR).eval()

    @torch.inference_mode()
    def __call__(self, names: list[str]) -> torch.Tensor:
        """One unit-length vector per name, so a dot product is the similarity."""
        batch = self.tokenizer(names, padding=True, truncation=True, return_tensors="pt")
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        return torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)
