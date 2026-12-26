"""Tests for adapter_config.json awareness, richer diagnostics, HF resolution, and CLI UX."""

from __future__ import annotations

import io
import json
import math
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from tensor_xray import (
    AdapterConfig,
    Header,
    Tensor,
    __version__,
    check_lora,
    discover_adapter_config,
    inspect,
    load_adapter_config,
)
from tensor_xray.__main__ import main
from tensor_xray.header import resolve_source
from tensor_xray.runtime import _verify_values


def _pack_tensors(weights: dict[str, tuple[str, list[int]]]) -> bytes:
    header: dict[str, object] = {}
    widths = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8, "U8": 1, "I32": 4}
    end = 0
    for name, (dtype, shape) in weights.items():
        start = end
        end += math.prod(shape) * widths[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
    raw = json.dumps(header).encode("utf8")
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + bytes(end)


def _hdr(**entries: tuple[tuple[int, ...], str]) -> Header:
    return Header({k: Tensor(s, d) for k, (s, d) in entries.items()}, 0, 0)


class ConfigAndDiagnostics(unittest.TestCase):
    def test_rslora_and_pattern_scales(self):
        cfg = AdapterConfig(
            r=16,
            lora_alpha=32,
            use_rslora=True,
            rank_pattern={"v_proj": 4},
            alpha_pattern={"v_proj": 16},
        )
        self.assertAlmostEqual(cfg.scale_for("model.layers.0.self_attn.q_proj"), 8.0)
        self.assertAlmostEqual(cfg.scale_for("model.layers.0.self_attn.v_proj"), 8.0)
        cfg_std = AdapterConfig(r=16, lora_alpha=32, use_rslora=False)
        self.assertAlmostEqual(cfg_std.scale_for("q_proj"), 2.0)

    def test_discover_and_load_adapter_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapter_model.safetensors"
            adapter.write_bytes(
                _pack_tensors(
                    {
                        "proj.lora_A.weight": ("F32", [4, 3]),
                        "proj.lora_B.weight": ("F32", [5, 4]),
                    }
                )
            )
            self.assertIsNone(discover_adapter_config(adapter))
            cfg_path = root / "adapter_config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 4,
                        "lora_alpha": 8,
                        "use_rslora": True,
                        "target_modules": ["proj", "k_proj"],
                    }
                ),
                encoding="utf8",
            )
            loaded = discover_adapter_config(adapter)
            assert loaded is not None
            self.assertTrue(loaded.use_rslora)
            self.assertAlmostEqual(loaded.scale_for("proj"), 8 / math.sqrt(4))
            self.assertEqual(load_adapter_config(root), loaded)
            self.assertEqual(resolve_source(root), str(adapter))

    def test_rich_lora_diagnostics(self):
        base = _hdr(**{"model.layers.0.q_proj.weight": ((4, 3), "BF16")})
        adapter = _hdr(
            **{
                "base_model.model.model.layers.0.q_proj.lora_A.weight": ((2, 3), "F32"),
                "base_model.model.model.layers.0.q_proj.lora_B.weight": (
                    (4, 2),
                    "BF16",
                ),
            }
        )
        cfg = AdapterConfig(r=8, lora_alpha=16, target_modules=("q_proj", "k_proj"))
        issues = check_lora(base, adapter, config=cfg)
        codes = {i.code for i in issues}
        self.assertIn("mixed_dtype", codes)
        self.assertIn("rank_mismatch", codes)
        self.assertIn("missing_target_module", codes)
        self.assertTrue(all(i.severity == "warning" for i in issues))

    def test_format_and_quantized_and_prefix_diagnostics(self):
        dora = _hdr(
            **{
                "p.lora_A.weight": ((2, 3), "F32"),
                "p.lora_B.weight": ((4, 2), "F32"),
                "p.lora_magnitude_vector": ((4,), "F32"),
            }
        )
        self.assertIn(
            "dora_unsupported",
            {i.code for i in check_lora(_hdr(**{"p.weight": ((4, 3), "F32")}), dora)},
        )

        diffusers = _hdr(
            **{
                "down.lora_down.weight": ((2, 3), "F32"),
                "down.lora_up.weight": ((4, 2), "F32"),
            }
        )
        self.assertIn(
            "diffusers_format", {i.code for i in check_lora(_hdr(), diffusers)}
        )

        named = _hdr(**{"p.lora_A.default.weight": ((2, 3), "F32")})
        self.assertIn("named_adapter", {i.code for i in check_lora(_hdr(), named)})

        quant_base = _hdr(**{"p.qweight": ((4, 3), "I32"), "p.qzeros": ((4, 1), "I32")})
        lin_adapter = _hdr(
            **{"p.lora_A.weight": ((2, 3), "F16"), "p.lora_B.weight": ((4, 2), "F16")}
        )
        quant_issues = check_lora(quant_base, lin_adapter)
        self.assertIn("quantized", quant_issues[0].detail.lower())

        mismatch_base = _hdr(**{"layers.0.q_proj.weight": ((4, 3), "F32")})
        mismatch_adapter = _hdr(
            **{
                "base_model.model.model.layers.0.q_proj.lora_A.weight": ((2, 3), "F32"),
                "base_model.model.model.layers.0.q_proj.lora_B.weight": ((4, 2), "F32"),
            }
        )
        hint_issues = check_lora(mismatch_base, mismatch_adapter)
        self.assertIn("Prefix mismatch", hint_issues[0].detail)

    def test_fan_in_fan_out_support(self):
        # GPT-2 Conv1D stores weight as (in=3, out=4)
        base = _hdr(**{"c_attn.weight": ((3, 4), "F32")})
        adapter = _hdr(
            **{
                "c_attn.lora_A.weight": ((2, 3), "F32"),
                "c_attn.lora_B.weight": ((4, 2), "F32"),
            }
        )
        cfg = AdapterConfig(fan_in_fan_out=True)
        self.assertEqual(check_lora(base, adapter, config=cfg), [])

        w = torch.zeros(3, 4)
        a = torch.ones(2, 3)
        b = torch.ones(4, 2)
        merged = w + (b @ a).t()
        issues = _verify_values(
            {"c_attn.weight": w},
            {"c_attn.weight": ("a", "b")},
            {"c_attn.weight": w}.get,
            {"a": a, "b": b}.get,
            {"c_attn.weight": merged}.get,
            1.0,
            None,
            None,
            fan_in_fan_out=True,
        )
        self.assertEqual(issues, [])

    def test_hf_shorthand_and_nan_json_rejection(self):
        def fake_exists(url: str) -> bool:
            return url.endswith("/model.safetensors.index.json")

        with patch("tensor_xray.header._url_exists", side_effect=fake_exists):
            resolved = resolve_source("hf:org/model@abc123")
        self.assertEqual(
            resolved,
            "https://huggingface.co/org/model/resolve/abc123/model.safetensors.index.json",
        )

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "nan.safetensors"
            raw = b'{"__metadata__":{"x":NaN}}'
            bad.write_bytes(struct.pack("<Q", len(raw)) + raw)
            with self.assertRaisesRegex(ValueError, "Non-standard JSON"):
                inspect(bad)

    def test_cli_global_json_version_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "m.safetensors"
            file.write_bytes(
                _pack_tensors({"w.weight": ("F32", [4, 4]), "b": ("F16", [4])})
            )
            with redirect_stdout(io.StringIO()) as out:
                code = main(["--json", "inspect", str(file), "--summary"])
            self.assertEqual(code, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["summary"]["total_params"], 20)
            self.assertEqual(payload["summary"]["shard_count"], 1)
            self.assertIn("F32", payload["summary"]["dtype_breakdown"])
            self.assertIn("F16", payload["summary"]["dtype_breakdown"])
            self.assertIn("estimated_memory_gib", payload["summary"])

            with (
                redirect_stdout(io.StringIO()) as ver,
                self.assertRaises(SystemExit) as ctx,
            ):
                main(["--version"])
            self.assertEqual(ctx.exception.code, 0)
            self.assertIn(__version__, ver.getvalue())

            # Warnings-only exit code is 0
            adapter = Path(tmp) / "a.safetensors"
            adapter.write_bytes(
                _pack_tensors(
                    {
                        "w.lora_A.weight": ("F16", [2, 4]),
                        "w.lora_B.weight": ("F16", [4, 2]),
                    }
                )
            )
            with redirect_stdout(io.StringIO()) as lora_out:
                lora_code = main(["lora", str(file), str(adapter), "--json"])
            self.assertEqual(lora_code, 0)
            lora_payload = json.loads(lora_out.getvalue())
            self.assertEqual(lora_payload["status"], "warnings")
            self.assertIn("transfer", lora_payload)

    def test_corrupted_adapter_config_fails_loudly(self):
        from urllib.error import HTTPError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.safetensors"
            adapter = root / "adapter_model.safetensors"
            base.write_bytes(_pack_tensors({"proj.weight": ("F32", [4, 4])}))
            adapter.write_bytes(
                _pack_tensors(
                    {
                        "proj.lora_A.weight": ("F32", [2, 4]),
                        "proj.lora_B.weight": ("F32", [4, 2]),
                    }
                )
            )
            (root / "adapter_config.json").write_text("{corrupt json", encoding="utf8")

            with self.assertRaises(ValueError):
                discover_adapter_config(adapter)

            with redirect_stdout(io.StringIO()) as out:
                code = main(["--json", "lora", str(base), str(adapter)])
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(out.getvalue())["status"], "error")

            with redirect_stdout(io.StringIO()) as out:
                code = main(
                    [
                        "--json",
                        "merge",
                        str(base),
                        str(adapter),
                        str(base),
                        "--scale",
                        "1",
                    ]
                )
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(out.getvalue())["status"], "error")

        # Remote 404 -> None, remote 500 -> raises.
        err_404 = HTTPError(
            "https://example.org/adapter_config.json",
            404,
            "Not Found",
            {},
            io.BytesIO(),
        )
        with patch("tensor_xray.config.load_adapter_config", side_effect=err_404):
            self.assertIsNone(
                discover_adapter_config("https://example.org/adapter.safetensors")
            )
        err_500 = HTTPError(
            "https://example.org/adapter_config.json",
            500,
            "Server Error",
            {},
            io.BytesIO(),
        )
        with (
            patch("tensor_xray.config.load_adapter_config", side_effect=err_500),
            self.assertRaises(HTTPError),
        ):
            discover_adapter_config("https://example.org/adapter.safetensors")

    def test_invalid_cli_flags_emit_json_when_requested(self):
        for argv in [
            ["--json", "inspect", "abc", "--bad"],
            ["inspect", "abc", "--bad", "--json"],
            ["--json"],
            ["merge", "a", "b", "c", "--scale", "notanumber", "--json"],
        ]:
            with (
                self.subTest(argv=argv),
                redirect_stdout(io.StringIO()) as out,
                self.assertRaises(SystemExit) as ctx,
            ):
                main(argv)
            self.assertEqual(ctx.exception.code, 2)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["status"], "error")
            self.assertIn("error", payload)

    def test_invalid_adapter_config_field_types_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "adapter_config.json"
            for bad in [
                {"r": 4, "lora_alpha": 8, "use_rslora": "false"},
                {"r": 4, "lora_alpha": 8, "use_dora": "true"},
                {"r": 4, "lora_alpha": 8, "fan_in_fan_out": 1},
                {"r": True, "lora_alpha": 8},
                {"r": 0, "lora_alpha": 8},
                {"r": 4, "lora_alpha": "8"},
                {"r": 4, "lora_alpha": 8, "target_modules": 123},
                {"r": 4, "lora_alpha": 8, "modules_to_save": "lm_head"},
                {"r": 4, "lora_alpha": 8, "rank_pattern": {"q": True}},
                {"r": 4, "lora_alpha": 8, "alpha_pattern": {"q": -1}},
                {"r": 4, "lora_alpha": 8, "peft_type": 42},
            ]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    cfg.write_text(json.dumps(bad), encoding="utf8")
                    load_adapter_config(cfg)
