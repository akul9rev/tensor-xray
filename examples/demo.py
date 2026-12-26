"""Create tiny synthetic files and demonstrate a silent reload conflict."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from tensor_xray import check_lora, inspect, verify_load, verify_merge


def demo(folder):
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    base, adapter, good, bad = [
        root / f"{key}.safetensors" for key in ("base", "adapter", "merged", "skipped")
    ]
    w = torch.eye(3)
    a = torch.tensor([[1.0, 2.0, 3.0]])
    b = torch.tensor([[2.0], [0.0], [1.0]])
    save_file({"proj.weight": w}, str(base))
    save_file({"proj.lora_A.weight": a, "proj.lora_B.weight": b}, str(adapter))
    save_file({"proj.weight": w + b @ a}, str(good))
    save_file({"proj.weight": w}, str(bad))
    # Split the same adapter across two files to exercise index resolution.
    parts = {
        "proj.lora_A.weight": ("a.safetensors", a),
        "proj.lora_B.weight": ("b.safetensors", b),
    }
    mapping = {}
    for key, (filename, tensor) in parts.items():
        save_file({key: tensor}, str(root / filename))
        mapping[key] = filename
    index = root / "adapter.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": mapping}), encoding="utf8")
    print("Sharded adapter issues", check_lora(inspect(base), inspect(index)))
    print("Shape issues", check_lora(inspect(base), inspect(adapter)))
    print("Correct merge", verify_merge(base, adapter, good, scale=1))
    print("Skipped merge", verify_merge(base, adapter, bad, scale=1))
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(3, 3)
    model.head = torch.nn.Linear(3, 3, bias=False)
    model.head.weight = model.embed.weight
    checkpoint = {"embed.weight": w, "head.weight": w + 1}
    print("PyTorch", model.load_state_dict(checkpoint, strict=True))
    print("After reload", verify_load(model, checkpoint))


if __name__ == "__main__":
    import sys

    demo(sys.argv[1] if len(sys.argv) > 1 else "demo-files")
