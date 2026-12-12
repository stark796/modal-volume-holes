"""Punch the same hole in a .pt and a .safetensors file. Who complains?"""

import os
import tempfile
import zipfile

import torch
from safetensors.torch import load_file, save_file

os.chdir(tempfile.mkdtemp())
weights = {"a": torch.randn(4_000_000), "b": torch.randn(4_000_000)}
torch.save(weights, "w.pt")
save_file(weights, "w.safetensors")

for path, load in [("w.pt", torch.load), ("w.safetensors", load_file)]:
    with open(path, "r+b") as f:
        f.seek(4_000_000)  # inside "a"
        f.write(bytes(4_000_000))
    zeros = (load(path)["a"] == 0).sum().item()
    print(f"{path}: loads without a word, {zeros:,} weights are now zero")

print("python's zipfile, asked about w.pt:", zipfile.ZipFile("w.pt").testzip(), "is corrupt")
