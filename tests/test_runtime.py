import tempfile
import unittest
from pathlib import Path

import torch

from tensor_xray import verify_load, verify_merge


class Runtime(unittest.TestCase):
    def test_conflicting_shared_weight(self):
        m = torch.nn.Module()
        m.a = m.b = torch.nn.Parameter(torch.ones(1))
        state = {"a": torch.zeros(1), "b": torch.ones(1)}
        self.assertFalse(m.load_state_dict(state, strict=True).missing_keys)
        self.assertEqual([f.tensor for f in verify_load(m, state)], ["a"])
        state["a"] = state["b"].clone()
        self.assertFalse(verify_load(m, state, tied=[("a", "b")]))
        m.a = torch.nn.Parameter(m.b.clone())
        self.assertEqual(verify_load(m, state, tied=[("a", "b")])[0].code, "untied")

    def test_stale_optimizer(self):
        m = torch.nn.Linear(2, 1, bias=False)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        state = {"weight": torch.ones(1, 2)}
        m.load_state_dict(state, assign=True)
        self.assertEqual(verify_load(m, state, opt)[0].code, "stale_optimizer")
        self.assertFalse(verify_load(m, state, torch.optim.SGD(m.parameters(), lr=0.1)))

    def test_nonfinite_and_zero(self):
        m = torch.nn.Linear(1, 1, bias=False)
        for value in [0.0, float("inf"), float("nan")]:
            s = {"weight": torch.tensor([[value]])}
            m.load_state_dict(s)
            self.assertEqual(
                [f.code for f in verify_load(m, s)], ["nonfinite"] if value else []
            )

    def test_merge(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            src, adapter, out = [
                str(Path(tmp) / key) for key in ("src", "adapter", "out")
            ]
            w = torch.eye(2)
            save_file({"p.weight": w, "bias": torch.zeros(2)}, src)
            save_file(
                {
                    "p.lora_A.weight": torch.ones(1, 2),
                    "p.lora_B.weight": torch.ones(2, 1),
                },
                adapter,
            )
            for delta, bias, issues in [
                (0.5, 0, []),
                (0, 0, ["p.weight"]),
                (0.5, 1, ["bias"]),
            ]:
                save_file({"p.weight": w + delta, "bias": torch.zeros(2) + bias}, out)
                self.assertEqual(
                    [f.tensor for f in verify_merge(src, adapter, out, scale=0.5)],
                    issues,
                )

    def test_sharded_merge_and_config_autoscale_and_leftover_lora(self):
        import json

        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            adapter_dir = root / "adapter"
            merged_dir = root / "merged"
            for d in (base_dir, adapter_dir, merged_dir):
                d.mkdir()
            w = torch.eye(4, dtype=torch.bfloat16)
            bias = torch.zeros(4, dtype=torch.bfloat16)
            a = torch.randn(2, 4, dtype=torch.bfloat16) * 0.25
            b = torch.randn(4, 2, dtype=torch.bfloat16) * 0.25
            scale = 8 / (2**0.5)  # rsLoRA: alpha / sqrt(r)
            merged_w = (w.float() + scale * (b.float() @ a.float())).to(torch.bfloat16)

            for folder, proj in ((base_dir, w), (merged_dir, merged_w)):
                save_file({"proj.weight": proj}, str(folder / "part-1.safetensors"))
                save_file({"proj.bias": bias}, str(folder / "part-2.safetensors"))
                (folder / "model.safetensors.index.json").write_text(
                    json.dumps(
                        {
                            "weight_map": {
                                "proj.weight": "part-1.safetensors",
                                "proj.bias": "part-2.safetensors",
                            }
                        }
                    ),
                    encoding="utf8",
                )
            save_file(
                {"proj.lora_A.weight": a, "proj.lora_B.weight": b},
                str(adapter_dir / "adapter_model.safetensors"),
            )
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 2,
                        "lora_alpha": 8,
                        "use_rslora": True,
                        "target_modules": ["proj"],
                    }
                ),
                encoding="utf8",
            )
            ok = verify_merge(base_dir, adapter_dir, merged_dir)
            self.assertEqual([i for i in ok if i.severity == "error"], [])

            # Leftover unmerged LoRA tensor in merged output is flagged explicitly.
            bad_merged = root / "bad_merged.safetensors"
            save_file(
                {
                    "proj.weight": merged_w,
                    "proj.bias": bias,
                    "proj.lora_A.weight": a,
                },
                str(bad_merged),
            )
            leftover = verify_merge(base_dir, adapter_dir, bad_merged)
            self.assertTrue(any("leftover unmerged LoRA" in i.detail for i in leftover))
