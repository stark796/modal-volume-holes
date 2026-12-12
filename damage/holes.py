"""Cut holes in a language model the way a truncated download does, and see what it costs."""

import json
import struct

import torch
import torch.nn.functional as F

BLOCK = 8 * 1024 * 1024  # Modal Volumes hand files over in 8 MiB blocks


class Holey:
    """A model whose weights can be zeroed by *file offset*, then put back."""

    def __init__(self, model, path, block=BLOCK):
        self.model, self.block = model.eval(), block
        self.params = dict(model.named_parameters())
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            self.size = f.seek(0, 2)
        header.pop("__metadata__", None)
        self.at = {k: [8 + n + o for o in v["data_offsets"]] for k, v in header.items()}
        self.width = {k: (b - a) // self.params[k].numel() for k, (a, b) in self.at.items()}
        self.blocks = -(-self.size // block)

    def spans(self, lo, hi):
        """Which slice of which tensor lives in bytes lo..hi of the file."""
        for k, (a, b) in self.at.items():
            if a < hi and b > lo:
                w = self.width[k]
                yield k, (max(a, lo) - a) // w, (min(b, hi) - a) // w

    def half(self, i, back=True):
        lo, hi = i * self.block, min(self.size, (i + 1) * self.block)
        mid = lo + (hi - lo) // 2
        return (mid, hi) if back else (lo, mid)

    def write_text(self, n=32, length=160):
        """The healthy model writes its own exam. No dataset, and no argument about which one."""
        start = torch.full((n, 1), self.model.config.bos_token_id, device=self.model.device)
        torch.manual_seed(0)
        with torch.no_grad():
            text = self.model.generate(start, do_sample=True, top_k=0, max_new_tokens=length, min_new_tokens=length)
        return self.sit(text)

    def sit(self, text):
        self.text = text.to(self.model.device)
        self.healthy = self.surprise()
        return text

    @torch.no_grad()
    def surprise(self):
        """Nats per token on the healthy model's text. The increase over healthy estimates KL(healthy || holed)."""
        total = 0.0
        for s in self.text.split(16):
            logits = self.model(s).logits[:, :-1].float()
            total += F.cross_entropy(logits.flatten(0, 1), s[:, 1:].flatten(), reduction="sum").item()
        return total / self.text[:, 1:].numel()

    def masked(self, masks):
        """Multiply whole tensors by masks ({name: mask}), measure, restore."""
        old = {k: self.params[k].data.clone() for k in masks}
        try:
            for k, m in masks.items():
                self.params[k].data *= m.to(self.params[k])
            return self.surprise() - self.healthy
        finally:
            for k in old:
                self.params[k].data.copy_(old[k])

    def damage(self, lo, hi, keep=0.0, seed=0, then=None):
        """Zero bytes lo..hi (or a random 1-keep of them), measure, restore."""
        g, saved = torch.Generator().manual_seed(seed), []
        for k, i, j in self.spans(lo, hi):
            w = self.params[k].data.view(-1)
            saved.append((w, i, j, w[i:j].clone()))
            w[i:j] *= (torch.rand(j - i, generator=g) < keep).to(w)
        try:
            cost = self.surprise() - self.healthy
            return (cost, then()) if then else cost
        finally:
            for w, i, j, old in saved:
                w[i:j] = old

    def suspects(self, most=400):
        """Single weights worth trying: big ones, and ones where |weight * gradient| is big, for their tensor."""
        logits = self.model(self.text).logits[:, :-1].float()
        F.cross_entropy(logits.flatten(0, 1), self.text[:, 1:].flatten()).backward()
        best = {}
        for k in self.at:
            p = self.params[k]
            for score in (p.data.abs(), (p.data * p.grad).abs()):
                values, idx = torch.topk(score.view(-1), min(4, p.numel()))
                typical = score.mean().item() or 1.0
                for v, i in zip(values.tolist(), idx.tolist()):
                    best[k, i] = max(best.get((k, i), 0), v / typical)
        self.model.zero_grad(set_to_none=True)
        return sorted(best, key=best.get, reverse=True)[:most]

    def without(self, tensor, i):
        """Zero one weight. Two bytes of the file."""
        off = self.at[tensor][0] + i * self.width[tensor]
        value = self.params[tensor].data.view(-1)[i].item()
        return dict(tensor=tensor, index=i, value=value, offset=off, cost=self.damage(off, off + self.width[tensor]))
