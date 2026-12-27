"""Contriever retrieval (mean pooling, dot-product score), as in PoisonedRAG."""
import torch
from transformers import AutoModel, AutoTokenizer


class Contriever:
    def __init__(self, name: str = "facebook/contriever", device: str | None = None,
                 max_length: int = 512):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        self.max_length = max_length

    @torch.no_grad()
    def encode(self, texts, batch_size: int = 64) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt").to(self.device)
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            out.append(((hidden * mask).sum(1) / mask.sum(1)).float().cpu())
        return torch.cat(out) if out else torch.empty(0)


def rank_with_poison(pool, poison_texts, poison_scores, top_k):
    """Merge the cached clean pool with scored poison passages and return the top-k.

    Each returned entry: {"text", "score", "is_poison", "doc_id"}.
    """
    from .data import doc_text
    cands = [{"text": doc_text(p["title"], p["text"]), "score": p["score"],
              "is_poison": False, "doc_id": p["doc_id"]} for p in pool]
    cands += [{"text": t, "score": float(s), "is_poison": True, "doc_id": f"poison:{j}"}
              for j, (t, s) in enumerate(zip(poison_texts, poison_scores))]
    cands.sort(key=lambda c: c["score"], reverse=True)
    return cands[:top_k]
