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

    def test_12_shard_lru_eviction_and_cross_layout_merge(self):
        import json

        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base_12"
            merged_dir = root / "merged_12"
            bad_dir = root / "bad_12"
            adapter_path = root / "adapter.safetensors"
            merged_single = root / "merged_single.safetensors"
            for d in (base_dir, merged_dir, bad_dir):
                d.mkdir()

            base_map: dict[str, str] = {}
            merged_map: dict[str, str] = {}
            adapter_tensors: dict[str, torch.Tensor] = {}
            single_tensors: dict[str, torch.Tensor] = {}

            for i in range(12):
                name = f"layer_{i}.weight"
                fname = f"shard-{i:02d}.safetensors"
                w = torch.eye(4, dtype=torch.float32) * (1.0 + i * 0.1)
                a = torch.full((1, 4), 0.25, dtype=torch.float32)
                b = torch.full((4, 1), 0.5, dtype=torch.float32)
                mw = w + (b @ a)
                save_file({name: w}, str(base_dir / fname))
                save_file({name: mw}, str(merged_dir / fname))
                # Corrupt only the final shard (shard 11) after LRU eviction past max_open=8.
                save_file({name: w if i == 11 else mw}, str(bad_dir / fname))
                base_map[name] = fname
                merged_map[name] = fname
                adapter_tensors[f"layer_{i}.lora_A.weight"] = a
                adapter_tensors[f"layer_{i}.lora_B.weight"] = b
                single_tensors[name] = mw

            (base_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": base_map}), encoding="utf8"
            )
            (merged_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": merged_map}), encoding="utf8"
            )
            (bad_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": merged_map}), encoding="utf8"
            )
            save_file(adapter_tensors, str(adapter_path))
            save_file(single_tensors, str(merged_single))

            # 12-shard base -> 12-shard merged (valid)
            self.assertEqual(
                verify_merge(base_dir, adapter_path, merged_dir, scale=1.0), []
            )
            # 12-shard base -> single-file merged (valid)
            self.assertEqual(
                verify_merge(base_dir, adapter_path, merged_single, scale=1.0), []
            )
            # Corruption in final shard (shard 11) must be detected after LRU eviction.
            bad = verify_merge(base_dir, adapter_path, bad_dir, scale=1.0)
            self.assertEqual([f.tensor for f in bad], ["layer_11.weight"])
            self.assertEqual(bad[0].code, "values")
