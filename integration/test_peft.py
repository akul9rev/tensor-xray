"""Exercise PEFT serialization and merge (F32 + BF16 + rsLoRA) without downloads."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file

from tensor_xray import check_lora, discover_adapter_config, inspect, verify_merge


class Export(unittest.TestCase):
    def test_linear_adapter_and_rslora_bf16(self) -> None:
        for dtype, use_rslora in [(torch.float32, False), (torch.bfloat16, True)]:
            with (
                self.subTest(dtype=dtype, use_rslora=use_rslora),
                tempfile.TemporaryDirectory() as directory,
                torch.random.fork_rng(devices=[]),
            ):
                root = Path(directory)
                base = root / "base.safetensors"
                wrong = root / "wrong.safetensors"
                merged = root / "merged.safetensors"
                adapter_dir = root / "adapter"
                adapter = adapter_dir / "adapter_model.safetensors"
                torch.manual_seed(17)
                model = torch.nn.Module()
                model.proj = torch.nn.Linear(8, 12, dtype=dtype)
                save_file(model.state_dict(), base)
                save_file(
                    {
                        **model.state_dict(),
                        "proj.weight": torch.ones(12, 16, dtype=dtype),
                    },
                    wrong,
                )

                config = LoraConfig(
                    r=4,
                    lora_alpha=12,
                    use_rslora=use_rslora,
                    target_modules=["proj"],
                )
                wrapped = get_peft_model(model, config)
                # PEFT initializes B to zero; fill with random values to test rounding.
                with torch.no_grad():
                    model.proj.lora_A["default"].weight.copy_(
                        torch.randn_like(model.proj.lora_A["default"].weight) * 0.25
                    )
                    model.proj.lora_B["default"].weight.copy_(
                        torch.randn_like(model.proj.lora_B["default"].weight) * 0.25
                    )
                wrapped.save_pretrained(adapter_dir, safe_serialization=True)
                cfg = discover_adapter_config(adapter)
                self.assertIsNotNone(cfg)
                update = inspect(adapter)
                self.assertEqual(len(update.tensors), 2)
                self.assertEqual(
                    [
                        i
                        for i in check_lora(inspect(base), update, config=cfg)
                        if i.severity == "error"
                    ],
                    [],
                )
                issues = check_lora(inspect(wrong), update, config=cfg)
                self.assertEqual(
                    [(i.code, i.tensor) for i in issues if i.severity == "error"],
                    [("shape", "proj.weight")],
                )

                save_file(wrapped.merge_and_unload().state_dict(), merged)
                # Auto-read scale (handles both alpha/r and alpha/sqrt(r)).
                merge_issues = verify_merge(base, adapter, merged)
                self.assertEqual([i for i in merge_issues if i.severity == "error"], [])

                skipped = verify_merge(base, adapter, base)
                skipped_errors = [i for i in skipped if i.severity == "error"]
                self.assertEqual(
                    [(i.code, i.tensor) for i in skipped_errors],
                    [("values", "proj.weight")],
                )
                self.assertIn("skipped", skipped_errors[0].detail)

                if use_rslora:
                    # Wrong naive alpha/r scale must be caught!
                    bad_scale = verify_merge(
                        base, adapter, merged, scale=config.lora_alpha / config.r
                    )
                    self.assertTrue(any(i.code == "scale_mismatch" for i in bad_scale))
                    self.assertTrue(any(i.code == "values" for i in bad_scale))
