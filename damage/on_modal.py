"""Zero part of each block of a model, up to ten containers at a time.

    modal run on_modal.py                                  # CPUs are enough for OPT-125m
    HOLES_GPU=L4 modal run on_modal.py --model facebook/opt-1.3b
"""

import json
import os

import modal

GPU = os.environ.get("HOLES_GPU")
PROMPT = "The strangest thing about the ocean is"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", "transformers==4.57.6", "safetensors", "numpy")
    .add_local_python_source("holes")
)
app = modal.App("holes", image=image)
vol = modal.Volume.from_name("holes", create_if_missing=True, version=2)
machine = dict(volumes={"/v": vol}, gpu=GPU, cpu=4, memory=4096, timeout=1800)


def load(model):
    import torch
    from holes import Holey
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(machine["cpu"])  # torch counts the host's cores, not ours
    home = f"/v/{model.split('/')[-1]}"
    lm = AutoModelForCausalLM.from_pretrained(home, dtype=torch.float32)
    return Holey(lm.to("cuda" if torch.cuda.is_available() else "cpu"), f"{home}/model.safetensors"), home


@app.function(**machine)
def write_exam(model: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    home = f"/v/{model.split('/')[-1]}"
    AutoTokenizer.from_pretrained(model).save_pretrained(home)
    # one safetensors file, left in the Volume so it can be downloaded (and broken) for real later
    AutoModelForCausalLM.from_pretrained(model, dtype=torch.float16).save_pretrained(home, max_shard_size="100GB")
    h, _ = load(model)
    torch.save(h.write_text().cpu(), f"{home}/exam.pt")
    vol.commit()
    h.sit(h.text[:8])  # a short exam is enough to pick suspects
    return dict(blocks=h.blocks, suspects=h.suspects())


@app.cls(max_containers=10, **machine)
class Breaker:
    model: str = modal.parameter()

    @modal.enter()
    def start(self):
        import torch
        from transformers import AutoTokenizer

        self.h, home = load(self.model)
        self.exam = torch.load(f"{home}/exam.pt")
        self.tok = AutoTokenizer.from_pretrained(home)

    def speak(self):
        ids = self.tok(PROMPT, return_tensors="pt").to(self.h.model.device)
        out = self.h.model.generate(**ids, do_sample=False, max_new_tokens=40)
        return self.tok.decode(out[0], skip_special_tokens=True)[len(PROMPT) :]

    @modal.method()
    def block(self, i: int):
        h = self.h
        h.sit(self.exam)
        if i < 0:
            return dict(block=i, back=0.0, front=0.0, says=self.speak())
        back, front = h.half(i), h.half(i, back=False)
        cost, says = h.damage(*back, then=self.speak)
        return dict(
            block=i, back=cost, front=h.damage(*front), says=says,
            # the same bytes again, but only half of them, at random
            scatter_back=[h.damage(*back, keep=0.5, seed=s) for s in range(3)],
            scatter_front=[h.damage(*front, keep=0.5, seed=s) for s in range(3)],
            tensors=[k for k, _, _ in h.spans(*back)],
        )  # fmt: skip

    @modal.method()
    def weights(self, some: list):
        self.h.sit(self.exam[:8])
        return [self.h.without(k, i) for k, i in some]


@app.local_entrypoint()
def main(model: str = "facebook/opt-125m"):
    exam = write_exam.remote(model)
    breaker, rows = Breaker(model=model), []
    for r in breaker.block.map(range(-1, exam["blocks"])):
        rows.append(r)
        name = "healthy " if r["block"] < 0 else f"block {r['block']:2}"
        print(f"{name}  back {r['back']:+.3f}  front {r['front']:+.3f}  {r['says'][:80]!r}", flush=True)
    s = exam["suspects"]
    tried = [w for some in breaker.weights.map([s[i : i + 20] for i in range(0, len(s), 20)]) for w in some]
    tried.sort(key=lambda w: -w["cost"])

    out = f"{model.split('/')[-1]}.json"
    with open(out, "w") as f:
        json.dump(dict(model=model, prompt=PROMPT, rows=rows, weights=tried), f, indent=1)
    print(f"\nthe deadliest two bytes (of {len(tried)} tried):")
    for w in tried[:8]:
        print(f"  {w['cost']:+.3f}  {w['tensor']}[{w['index']}] = {w['value']:.3f}   byte {w['offset']}")
    print(f"\nsaved {out}")
