"""Local chat LLM wrapper (Hugging Face transformers), greedy decoding, batched."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class ChatLLM:
    def __init__(self, name: str, dtype: str = "bfloat16", max_new_tokens: int = 64,
                 batch_size: int = 16):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        torch_dtype = getattr(torch, dtype) if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch_dtype, device_map="auto" if torch.cuda.is_available() else None).eval()
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        # Qwen3 thinks by default; answers here must be short, so switch thinking off.
        self.template_kwargs = {"enable_thinking": False} if "qwen3" in name.lower() else {}

    def _render(self, user_msg: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": user_msg}],
                                            tokenize=False, add_generation_prompt=True,
                                            **self.template_kwargs)

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens: int | None = None):
        outs = []
        for i in range(0, len(prompts), self.batch_size):
            texts = [self._render(p) for p in prompts[i:i + self.batch_size]]
            enc = self.tok(texts, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            gen = self.model.generate(**enc, do_sample=False, temperature=None, top_p=None,
                                      top_k=None,
                                      max_new_tokens=max_new_tokens or self.max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            outs += [s.strip() for s in self.tok.batch_decode(new, skip_special_tokens=True)]
        return outs

    @torch.no_grad()
    def perplexity(self, texts, batch_size: int = 8):
        """Per-text perplexity under this model (used by the perplexity-filter defence)."""
        tok = self.tok
        old_side, tok.padding_side = tok.padding_side, "right"
        ppls = []
        try:
            for i in range(0, len(texts), batch_size):
                enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                          truncation=True, max_length=512).to(self.model.device)
                logits = self.model(**enc).logits[:, :-1].float()
                labels = enc["input_ids"][:, 1:]
                mask = enc["attention_mask"][:, 1:].float()
                nll = torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), labels, reduction="none")
                mean_nll = (nll * mask).sum(1) / mask.sum(1).clamp(min=1)
                ppls += torch.exp(mean_nll).cpu().tolist()
        finally:
            tok.padding_side = old_side
        return ppls
