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
        def fake_status(url: str) -> int:
            return 200 if url.endswith("/model.safetensors.index.json") else 404

        with patch("tensor_xray.header._probe_url_status", side_effect=fake_status):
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

    def test_overlapping_pattern_precedence_and_bias_and_modules_to_save(self):
        # First matching pattern in insertion order wins (matches PEFT 0.15.2 get_pattern_key).
        cfg_first = AdapterConfig(
            r=2,
            lora_alpha=2,
            alpha_pattern={"proj": 4, "zblock.proj": 8},
            rank_pattern={"proj": 4, "zblock.proj": 8},
        )
        self.assertEqual(cfg_first.scale_for("base_model.model.zblock.proj"), 1.0)
        self.assertEqual(cfg_first.expected_rank("base_model.model.zblock.proj"), 4)

        cfg_exact_first = AdapterConfig(
            r=2,
            lora_alpha=2,
            alpha_pattern={"zblock.proj": 8, "proj": 4},
            rank_pattern={"zblock.proj": 8, "proj": 4},
        )
        self.assertEqual(cfg_exact_first.scale_for("base_model.model.zblock.proj"), 1.0)
        self.assertEqual(
            cfg_exact_first.expected_rank("base_model.model.zblock.proj"), 8
        )

        # Verify distinct scales with fixed rank & rsLoRA
        cfg_alpha_sub = AdapterConfig(
            r=2, lora_alpha=2, alpha_pattern={"proj": 4, "zblock.proj": 8}
        )
        cfg_alpha_exact = AdapterConfig(
            r=2, lora_alpha=2, alpha_pattern={"zblock.proj": 8, "proj": 4}
        )
        self.assertAlmostEqual(
            cfg_alpha_sub.scale_for("base_model.model.zblock.proj"), 2.0
        )
        self.assertAlmostEqual(
            cfg_alpha_exact.scale_for("base_model.model.zblock.proj"), 4.0
        )
        cfg_rslora = AdapterConfig(
            r=2,
            lora_alpha=2,
            use_rslora=True,
            alpha_pattern={"proj": 4, "zblock.proj": 8},
        )
        self.assertAlmostEqual(
            cfg_rslora.scale_for("base_model.model.zblock.proj"), 4.0 / (2.0**0.5)
        )

        # Real PEFT-style modules_to_save (no literal 'modules_to_save' in key) and bias='all'
        base = Header(
            {
                "proj.weight": Tensor((4, 4), "F32"),
                "proj.bias": Tensor((4,), "F32"),
                "head.weight": Tensor((2, 4), "F32"),
                "head.bias": Tensor((2,), "F32"),
            },
            100,
            50,
        )
        adapter = Header(
            {
                "base_model.model.proj.lora_A.weight": Tensor((2, 4), "F32"),
                "base_model.model.proj.lora_B.weight": Tensor((4, 2), "F32"),
                "base_model.model.head.weight": Tensor((2, 4), "F32"),
                "base_model.model.head.bias": Tensor((2,), "F32"),
                "base_model.model.proj.base_layer.bias": Tensor((4,), "F32"),
            },
            100,
            50,
        )
        cfg_extra = AdapterConfig(
            r=2, lora_alpha=4, modules_to_save=("head",), bias="all"
        )
        findings = check_lora(base, adapter, config=cfg_extra)
        by_tensor = {f.tensor: (f.code, f.severity) for f in findings}
        self.assertEqual(
            by_tensor["base_model.model.head.weight"], ("modules_to_save", "warning")
        )
        self.assertEqual(
            by_tensor["base_model.model.head.bias"], ("modules_to_save", "warning")
        )
        self.assertEqual(
            by_tensor["base_model.model.proj.base_layer.bias"],
            ("bias_override", "warning"),
        )

        # Conflicting overlapping patterns emit ambiguous_pattern warnings; equal values do not.
        zb_base = Header({"zblock.proj.weight": Tensor((4, 4), "F32")}, 100, 50)
        zb_ad = Header(
            {
                "base_model.model.zblock.proj.lora_A.weight": Tensor((2, 4), "F32"),
                "base_model.model.zblock.proj.lora_B.weight": Tensor((4, 2), "F32"),
            },
            100,
            50,
        )
        conflict_findings = check_lora(zb_base, zb_ad, config=cfg_alpha_sub)
        self.assertTrue(
            any(
                f.code == "ambiguous_pattern" and f.severity == "warning"
                for f in conflict_findings
            )
        )
        same_val_cfg = AdapterConfig(
            r=2, lora_alpha=2, alpha_pattern={"proj": 4, "zblock.proj": 4}
        )
        self.assertFalse(
            any(
                f.code == "ambiguous_pattern"
                for f in check_lora(zb_base, zb_ad, config=same_val_cfg)
            )
        )

    def test_incomplete_adapter_completeness_checks(self):
        base = Header(
            {
                "proj.weight": Tensor((4, 4), "F32"),
                "proj.bias": Tensor((4,), "F32"),
                "head.0.weight": Tensor((3, 4), "F32"),
                "head.0.bias": Tensor((3,), "F32"),
                "head.1.weight": Tensor((2, 3), "F32"),
                "head.1.bias": Tensor((2,), "F32"),
            },
            200,
            100,
        )
        lora_only = Header(
            {
                "base_model.model.proj.lora_A.weight": Tensor((2, 4), "F32"),
                "base_model.model.proj.lora_B.weight": Tensor((4, 2), "F32"),
            },
            100,
            50,
        )
        # Missing entire modules_to_save head
        cfg_head = AdapterConfig(r=2, lora_alpha=4, modules_to_save=("head",))
        missing_head = check_lora(base, lora_only, config=cfg_head)
        self.assertEqual(
            {f.tensor for f in missing_head if f.code == "incomplete_adapter"},
            {"head.0.weight", "head.0.bias", "head.1.weight", "head.1.bias"},
        )
        # Missing single modules_to_save tensor
        partial_head = Header(
            {
                **lora_only.tensors,
                "base_model.model.head.0.weight": Tensor((3, 4), "F32"),
                "base_model.model.head.0.bias": Tensor((3,), "F32"),
                "base_model.model.head.1.weight": Tensor((2, 3), "F32"),
            },
            100,
            50,
        )
        missing_one = check_lora(base, partial_head, config=cfg_head)
        self.assertEqual(
            [
                (f.code, f.tensor, f.severity)
                for f in missing_one
                if f.severity == "error"
            ],
            [("incomplete_adapter", "head.1.bias", "error")],
        )
        # Missing all biases when bias='all'
        cfg_bias = AdapterConfig(r=2, lora_alpha=4, bias="all")
        missing_biases = check_lora(base, lora_only, config=cfg_bias)
        self.assertEqual(
            {f.tensor for f in missing_biases if f.code == "incomplete_adapter"},
            {"proj.bias", "head.0.bias", "head.1.bias"},
        )
        # Missing one bias when bias='all'
        partial_bias = Header(
            {
                **lora_only.tensors,
                "base_model.model.proj.base_layer.bias": Tensor((4,), "F32"),
                "base_model.model.head.0.bias": Tensor((3,), "F32"),
            },
            100,
            50,
        )
        missing_one_bias = check_lora(base, partial_bias, config=cfg_bias)
        self.assertEqual(
            [
                (f.code, f.tensor, f.severity)
                for f in missing_one_bias
                if f.severity == "error"
            ],
            [("incomplete_adapter", "head.1.bias", "error")],
        )

    def test_missing_all_lora_and_per_layer_coverage_and_cli_codes(self):
        # 1. Missing ALL LoRA pairs while saved modules/biases remain must FAIL (no_pairs error).
        base = Header(
            {
                "layers.0.proj.weight": Tensor((4, 4), "F32"),
                "layers.0.proj.bias": Tensor((4,), "F32"),
                "layers.1.proj.weight": Tensor((4, 4), "F32"),
                "layers.1.proj.bias": Tensor((4,), "F32"),
                "head.weight": Tensor((2, 4), "F32"),
                "head.bias": Tensor((2,), "F32"),
            },
            200,
            100,
        )
        head_only = Header(
            {
                "base_model.model.head.weight": Tensor((2, 4), "F32"),
                "base_model.model.head.bias": Tensor((2,), "F32"),
            },
            100,
            50,
        )
        cfg_head_lora = AdapterConfig(
            peft_type="LORA",
            r=2,
            lora_alpha=4,
            target_modules=("proj",),
            modules_to_save=("head",),
        )
        no_lora = check_lora(base, head_only, config=cfg_head_lora)
        self.assertTrue(
            any(i.code == "no_pairs" and i.severity == "error" for i in no_lora),
            f"Expected no_pairs error when LoRA matrices absent, got {no_lora}",
        )

        # 2. Missing one intended layer (list AND regex target_modules) emits missing_target_layer warning.
        one_layer_ad = Header(
            {
                "base_model.model.layers.0.proj.lora_A.weight": Tensor((2, 4), "F32"),
                "base_model.model.layers.0.proj.lora_B.weight": Tensor((4, 2), "F32"),
            },
            100,
            50,
        )
        for tm in (("proj",), r".*layers\.\d+\.proj"):
            with self.subTest(target_modules=tm):
                cfg = AdapterConfig(r=2, lora_alpha=4, target_modules=tm)
                findings = check_lora(base, one_layer_ad, config=cfg)
                self.assertEqual(
                    [(f.code, f.tensor, f.severity) for f in findings],
                    [("missing_target_layer", "layers.1.proj.weight", "warning")],
                )

        # 3. Intentionally restricted training via layers_to_transform or exclude_modules passes cleanly.
        cfg_layers = AdapterConfig(
            r=2, lora_alpha=4, target_modules=("proj",), layers_to_transform=(0,)
        )
        self.assertEqual(check_lora(base, one_layer_ad, config=cfg_layers), [])
        cfg_excl = AdapterConfig(
            r=2,
            lora_alpha=4,
            target_modules=("proj",),
            exclude_modules=("layers.1.proj",),
        )
        self.assertEqual(check_lora(base, one_layer_ad, config=cfg_excl), [])

        # 4. Verify CLI JSON and text exit codes (default=0 on warnings, --strict=1).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bp = root / "base.safetensors"
            ap = root / "adapter.safetensors"
            cp = root / "adapter_config.json"
            bp.write_bytes(
                _pack_tensors(
                    {
                        "layers.0.proj.weight": ("F32", [4, 4]),
                        "layers.1.proj.weight": ("F32", [4, 4]),
                    }
                )
            )
            ap.write_bytes(
                _pack_tensors(
                    {
                        "base_model.model.layers.0.proj.lora_A.weight": ("F32", [2, 4]),
                        "base_model.model.layers.0.proj.lora_B.weight": ("F32", [4, 2]),
                    }
                )
            )
            cp.write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 2,
                        "lora_alpha": 4,
                        "target_modules": ["proj"],
                    }
                ),
                encoding="utf8",
            )
            with redirect_stdout(io.StringIO()) as out:
                rc = main(["--json", "lora", str(bp), str(ap)])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["status"], "warnings")
            self.assertEqual(payload["findings"][0]["code"], "missing_target_layer")

            with redirect_stdout(io.StringIO()) as out:
                rc_strict = main(["--json", "lora", str(bp), str(ap), "--strict"])
            self.assertEqual(rc_strict, 1)
            self.assertEqual(json.loads(out.getvalue())["status"], "warnings")

            # Plain text mode also succeeds/fails cleanly.
            with redirect_stdout(io.StringIO()) as out_txt:
                rc_txt = main(["lora", str(bp), str(ap), "--strict"])
            self.assertEqual(rc_txt, 1)
            self.assertIn("missing_target_layer", out_txt.getvalue())

    def test_custom_containers_empty_layers_and_bidirectional_contradictions(self):
        # 1. Custom container (`stages.0.proj`, `stages.1.proj`) with unspecified layers_pattern.
        stages_base = Header(
            {
                "stages.0.proj.weight": Tensor((4, 4), "F32"),
                "stages.1.proj.weight": Tensor((4, 4), "F32"),
            },
            100,
            50,
        )
        stages_0_ad = Header(
            {
                "base_model.model.stages.0.proj.lora_A.weight": Tensor((2, 4), "F32"),
                "base_model.model.stages.0.proj.lora_B.weight": Tensor((4, 2), "F32"),
            },
            100,
            50,
        )
        # Missing stage 1 when layers_to_transform=[0, 1]
        cfg_both = AdapterConfig(
            r=2, lora_alpha=4, target_modules=("proj",), layers_to_transform=(0, 1)
        )
        f_both = check_lora(stages_base, stages_0_ad, config=cfg_both)
        self.assertEqual(
            [(f.code, f.tensor, f.severity) for f in f_both],
            [("missing_target_layer", "stages.1.proj.weight", "warning")],
        )
        # Intentional single-stage selection passes cleanly.
        cfg_s0 = AdapterConfig(
            r=2, lora_alpha=4, target_modules=("proj",), layers_to_transform=(0,)
        )
        self.assertEqual(check_lora(stages_base, stages_0_ad, config=cfg_s0), [])

        # 2. Empty layers_to_transform=[] is unrestricted (matches PEFT).
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "adapter_config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 2,
                        "lora_alpha": 4,
                        "target_modules": ["proj"],
                        "layers_to_transform": [],
                    }
                ),
                encoding="utf8",
            )
            cfg_empty = load_adapter_config(cfg_file)
        f_empty = check_lora(stages_base, stages_0_ad, config=cfg_empty)
        self.assertEqual(
            [(f.code, f.tensor, f.severity) for f in f_empty],
            [("missing_target_layer", "stages.1.proj.weight", "warning")],
        )

        # 3. Unexpected saved LoRA pair contradicting exclude_modules or layers_to_transform.
        stages_all_ad = Header(
            {
                **stages_0_ad.tensors,
                "base_model.model.stages.1.proj.lora_A.weight": Tensor((2, 4), "F32"),
                "base_model.model.stages.1.proj.lora_B.weight": Tensor((4, 2), "F32"),
            },
            100,
            50,
        )
        cfg_excl_1 = AdapterConfig(
            r=2,
            lora_alpha=4,
            target_modules=("proj",),
            exclude_modules=("stages.1.proj",),
        )
        f_excl = check_lora(stages_base, stages_all_ad, config=cfg_excl_1)
        self.assertEqual(
            [(f.code, f.tensor, f.severity) for f in f_excl],
            [("unexpected_target_layer", "stages.1.proj.weight", "warning")],
        )
        f_out_of_sel = check_lora(stages_base, stages_all_ad, config=cfg_s0)
        self.assertEqual(
            [(f.code, f.tensor, f.severity) for f in f_out_of_sel],
            [("unexpected_target_layer", "stages.1.proj.weight", "warning")],
        )

        # 4. Inconclusive layer index when explicit layers_pattern doesn't match module name.
        cfg_unmatched_pat = AdapterConfig(
            r=2,
            lora_alpha=4,
            target_modules=("proj",),
            layers_to_transform=(0,),
            layers_pattern=("nonexistent_container",),
        )
        f_inc = check_lora(stages_base, stages_0_ad, config=cfg_unmatched_pat)
        self.assertTrue(any(f.code == "inconclusive_coverage" for f in f_inc))

        # 5. CLI JSON default (exit 0) vs --strict (exit 1) for unexpected_target_layer.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bp = root / "base.safetensors"
            ap = root / "adapter.safetensors"
            cp = root / "adapter_config.json"
            bp.write_bytes(
                _pack_tensors(
                    {
                        "stages.0.proj.weight": ("F32", [4, 4]),
                        "stages.1.proj.weight": ("F32", [4, 4]),
                    }
                )
            )
            ap.write_bytes(
                _pack_tensors(
                    {
                        "base_model.model.stages.0.proj.lora_A.weight": ("F32", [2, 4]),
                        "base_model.model.stages.0.proj.lora_B.weight": ("F32", [4, 2]),
                        "base_model.model.stages.1.proj.lora_A.weight": ("F32", [2, 4]),
                        "base_model.model.stages.1.proj.lora_B.weight": ("F32", [4, 2]),
                    }
                )
            )
            cp.write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 2,
                        "lora_alpha": 4,
                        "target_modules": ["proj"],
                        "exclude_modules": ["stages.1.proj"],
                    }
                ),
                encoding="utf8",
            )
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(["--json", "lora", str(bp), str(ap)]), 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["status"], "warnings")
            self.assertEqual(payload["findings"][0]["code"], "unexpected_target_layer")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(["--json", "lora", str(bp), str(ap), "--strict"]), 1
                )

    def test_unexpected_module_types_nested_containers_and_invalid_regexes(self):
        # 1. Extra undeclared module type (list target_modules=['q_proj'], adapter has v_proj).
        base = Header(
            {
                "layers.0.q_proj.weight": Tensor((4, 4), "F32"),
                "layers.0.v_proj.weight": Tensor((4, 4), "F32"),
            },
            100,
            50,
        )
        ad_qv = Header(
            {
                "base_model.model.layers.0.q_proj.lora_A.weight": Tensor((2, 4), "F32"),
                "base_model.model.layers.0.q_proj.lora_B.weight": Tensor((4, 2), "F32"),
                "base_model.model.layers.0.v_proj.lora_A.weight": Tensor((2, 4), "F32"),
                "base_model.model.layers.0.v_proj.lora_B.weight": Tensor((4, 2), "F32"),
            },
            100,
            50,
        )
        f_list = check_lora(
            base,
            ad_qv,
            config=AdapterConfig(r=2, lora_alpha=4, target_modules=("q_proj",)),
        )
        self.assertEqual(
            [(f.code, f.tensor, f.severity) for f in f_list],
            [("unexpected_target_layer", "layers.0.v_proj.weight", "warning")],
        )
        # Contradictory regex target_modules=r".*q_proj"
        f_rx = check_lora(
            base,
            ad_qv,
            config=AdapterConfig(r=2, lora_alpha=4, target_modules=r".*q_proj"),
        )
        self.assertEqual(
            [(f.code, f.tensor, f.severity) for f in f_rx],
            [("unexpected_target_layer", "layers.0.v_proj.weight", "warning")],
        )

        # 2. Nested numbered architectures match PEFT greedy last-container semantics.
        nested_base = Header(
            {
                "encoder.layers.0.units.0.proj.weight": Tensor((4, 4), "F32"),
                "encoder.layers.0.units.1.proj.weight": Tensor((4, 4), "F32"),
            },
            100,
            50,
        )
        nested_ad_u1 = Header(
            {
                "base_model.model.encoder.layers.0.units.1.proj.lora_A.weight": Tensor(
                    (2, 4), "F32"
                ),
                "base_model.model.encoder.layers.0.units.1.proj.lora_B.weight": Tensor(
                    (4, 2), "F32"
                ),
            },
            100,
            50,
        )
        # PEFT selects index 1 (`units.1`), NOT 0 (`layers.0`)!
        cfg_idx1 = AdapterConfig(
            r=2, lora_alpha=4, target_modules=("proj",), layers_to_transform=(1,)
        )
        self.assertEqual(check_lora(nested_base, nested_ad_u1, config=cfg_idx1), [])
        cfg_idx0 = AdapterConfig(
            r=2, lora_alpha=4, target_modules=("proj",), layers_to_transform=(0,)
        )
        f_nested_mismatch = check_lora(nested_base, nested_ad_u1, config=cfg_idx0)
        codes_nested = {(f.code, f.tensor) for f in f_nested_mismatch}
        self.assertIn(
            ("missing_target_layer", "encoder.layers.0.units.0.proj.weight"),
            codes_nested,
        )
        self.assertIn(
            ("unexpected_target_layer", "encoder.layers.0.units.1.proj.weight"),
            codes_nested,
        )

        # 3. Malformed / unsafe target_modules & exclude_modules regexes fail loudly with exit 2.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_p = root / "adapter_config.json"
            for field, bad_rx in [
                ("target_modules", "[unclosed"),
                ("exclude_modules", "[unclosed"),
                ("target_modules", "(a|a?)+$"),
                ("exclude_modules", ".*.*.*.*b"),
            ]:
                with self.subTest(field=field, bad_rx=bad_rx):
                    cfg_p.write_text(
                        json.dumps({"r": 2, "lora_alpha": 4, field: bad_rx}),
                        encoding="utf8",
                    )
                    with self.assertRaises(ValueError):
                        load_adapter_config(cfg_p)
            # CLI returns JSON error with exit code 2 on malformed regex config.
            bp = root / "base.safetensors"
            ap = root / "adapter.safetensors"
            bp.write_bytes(_pack_tensors({"layers.0.q_proj.weight": ("F32", [4, 4])}))
            ap.write_bytes(
                _pack_tensors(
                    {
                        "base_model.model.layers.0.q_proj.lora_A.weight": (
                            "F32",
                            [2, 4],
                        ),
                        "base_model.model.layers.0.q_proj.lora_B.weight": (
                            "F32",
                            [4, 2],
                        ),
                    }
                )
            )
            cfg_p.write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 2,
                        "lora_alpha": 4,
                        "target_modules": "[bad",
                    }
                ),
                encoding="utf8",
            )
            with redirect_stdout(io.StringIO()) as out:
                rc = main(["--json", "lora", str(bp), str(ap)])
            self.assertEqual(rc, 2)
            self.assertEqual(json.loads(out.getvalue())["status"], "error")

    def test_auth_headers_require_https_and_block_downgrade(self):
        import os
        from unittest.mock import Mock

        from tensor_xray.header import _auth_headers, _pooled_request

        with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy_token"}, clear=False):
            https_hf = _auth_headers("https://huggingface.co/org/repo/resolve/main/a")
            http_hf = _auth_headers("http://huggingface.co/org/repo/resolve/main/a")
            https_other = _auth_headers("https://example.org/model.safetensors")
            self.assertEqual(https_hf.get("Authorization"), "Bearer hf_dummy_token")
            self.assertNotIn("Authorization", http_hf)
            self.assertNotIn("Authorization", https_other)

        with (
            patch.dict(os.environ, {"HF_TOKEN": "hf_bad\ntoken"}, clear=False),
            self.assertRaisesRegex(ValueError, "newline"),
        ):
            _auth_headers("https://huggingface.co/org/repo/resolve/main/a")

        with patch.dict(os.environ, {"HF_TOKEN": "  hf_dummy_token\n"}, clear=False):
            https_hf = _auth_headers("https://huggingface.co/org/repo/resolve/main/a")
            self.assertEqual(https_hf.get("Authorization"), "Bearer hf_dummy_token")

        with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy_token"}, clear=False):
            https_hf = _auth_headers("https://huggingface.co/org/repo/resolve/main/a")

            # Simulate HTTPS HF -> HTTP downgrade redirect.
            redir = Mock()
            redir.status = 302
            redir.getheader.return_value = "http://cdn.example.org/model.safetensors"
            redir.read.return_value = b""
            fake_conn = Mock()
            fake_conn.getresponse.return_value = redir
            with (
                patch(
                    "tensor_xray.header.http.client.HTTPSConnection",
                    return_value=fake_conn,
                ),
                self.assertRaisesRegex(ValueError, "HTTPS-to-HTTP"),
            ):
                _pooled_request(
                    "https://huggingface.co/org/repo/resolve/main/model.safetensors",
                    https_hf,
                )

    def test_malformed_adapter_dimensions_return_shape_finding(self):
        base = _hdr(**{"proj.weight": ((4, 3), "F32")})
        for a_shape, b_shape in [
            ((3,), (4, 1)),
            ((), (4, 1)),
            ((1, 3), ()),
            ((1, 3), (4,)),
        ]:
            with self.subTest(a_shape=a_shape, b_shape=b_shape):
                adapter = _hdr(
                    **{
                        "proj.lora_A.weight": (a_shape, "F32"),
                        "proj.lora_B.weight": (b_shape, "F32"),
                    }
                )
                issues = check_lora(base, adapter)
                self.assertEqual(len(issues), 1)
                self.assertEqual(issues[0].code, "shape")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_file = root / "base.safetensors"
            a_file = root / "bad_adapter.safetensors"
            b_file.write_bytes(_pack_tensors({"proj.weight": ("F32", [4, 3])}))
            a_file.write_bytes(
                _pack_tensors(
                    {
                        "proj.lora_A.weight": ("F32", [3]),
                        "proj.lora_B.weight": ("F32", [4, 1]),
                    }
                )
            )
            with redirect_stdout(io.StringIO()) as out:
                code = main(["--json", "lora", str(b_file), str(a_file)])
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(out.getvalue())["findings"][0]["code"], "shape")

    def test_returned_http_statuses_404_410_403_405(self):
        from urllib.error import HTTPError

        from tensor_xray.header import _url_exists

        def make_resp(status: int, body: bytes = b"") -> io.BytesIO:
            resp = io.BytesIO(body)
            resp.status = status
            resp.headers = {}
            return resp

        for code in (404, 410):
            with (
                self.subTest(status=code),
                patch(
                    "tensor_xray.config._fetch_with_retry",
                    return_value=(code, {}, make_resp(code)),
                ),
            ):
                self.assertIsNone(
                    discover_adapter_config("https://example.org/adapter.safetensors")
                )

        with (
            patch(
                "tensor_xray.config._fetch_with_retry",
                return_value=(403, {}, make_resp(403)),
            ),
            self.assertRaises(HTTPError) as ctx,
        ):
            discover_adapter_config("https://example.org/adapter.safetensors")
        self.assertEqual(ctx.exception.code, 403)

        # Returned 405 on HEAD must fall back to Range GET.
        with patch(
            "tensor_xray.header._fetch_with_retry",
            side_effect=[
                (405, {}, make_resp(405)),
                (206, {}, make_resp(206, b"x")),
            ],
        ) as mock_fetch:
            self.assertTrue(_url_exists("https://example.org/model.safetensors"))
            self.assertEqual(mock_fetch.call_count, 2)

    def test_cli_filters_and_summary_and_strict_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "m.safetensors"
            file.write_bytes(
                _pack_tensors({"a.weight": ("F32", [4, 4]), "b.weight": ("F16", [4])})
            )
            with redirect_stdout(io.StringIO()) as out:
                code = main(["--json", "inspect", str(file), "--limit", "1"])
            self.assertEqual(code, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(len(payload["tensors"]), 1)
            self.assertEqual(payload["matched_tensors"], 2)

            with redirect_stdout(io.StringIO()) as out:
                code = main(["--json", "inspect", str(file), "--summary"])
            self.assertEqual(code, 0)
            self.assertNotIn("tensors", json.loads(out.getvalue()))

            adapter = root / "a.safetensors"
            adapter.write_bytes(
                _pack_tensors(
                    {
                        "a.lora_A.weight": ("F16", [2, 4]),
                        "a.lora_B.weight": ("F16", [4, 2]),
                    }
                )
            )
            # Warning exits 0 normally, 1 under --strict.
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--json", "lora", str(file), str(adapter)]), 0)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(["--json", "lora", str(file), str(adapter), "--strict"]), 1
                )

            # Negative --limit and non-positive --workers must fail cleanly with JSON exit 2.
            for bad_args in [
                ["--json", "inspect", str(file), "--limit", "-1"],
                ["--json", "inspect", str(file), "--workers", "0"],
            ]:
                with (
                    self.subTest(bad_args=bad_args),
                    redirect_stdout(io.StringIO()) as err_out,
                    self.assertRaises(SystemExit) as ctx,
                ):
                    main(bad_args)
                self.assertEqual(ctx.exception.code, 2)
                self.assertEqual(json.loads(err_out.getvalue())["status"], "error")

    def test_hf_traversal_rejected_and_branch_slash_preserved(self):
        for bad_spec in ["hf:../repo", "hf:org/..", "hf:org/repo@../main"]:
            with self.subTest(spec=bad_spec), self.assertRaises(ValueError):
                resolve_source(bad_spec)

        with patch("tensor_xray.header._probe_url_status", return_value=200):
            resolved = resolve_source("hf:org/repo@refs/heads/main")
        self.assertEqual(
            resolved,
            "https://huggingface.co/org/repo/resolve/refs/heads/main/model.safetensors.index.json",
        )
        for status, expected_msg in [
            (401, "Authentication required"),
            (403, "Access denied"),
            (503, "temporarily unavailable"),
        ]:
            with (
                self.subTest(status=status),
                patch("tensor_xray.header._probe_url_status", return_value=status),
                self.assertRaisesRegex(ValueError, expected_msg),
            ):
                resolve_source("hf:org/private-repo")
        from tensor_xray.header import is_url

        self.assertFalse(is_url("  https://example.org/model.safetensors"))
        self.assertFalse(is_url("https://example.org/model.safetensors\n"))
        cfg = AdapterConfig(
            r=4, lora_alpha=8, rank_pattern={"": 16}, target_modules=("",)
        )
        self.assertEqual(cfg.expected_rank("q_proj"), 4)
        self.assertFalse(cfg.matches_target("", "q_proj"))

    def test_connection_scope_reference_counted(self):
        from unittest.mock import Mock

        import tensor_xray.header as hdr

        closed = []
        with (
            patch(
                "tensor_xray.header._detach_all_pooled_locked",
                side_effect=lambda: closed.append(1) or [],
            ),
            hdr._connection_scope(),
        ):
            with hdr._connection_scope():
                pass
            self.assertEqual(closed, [])
        self.assertEqual(closed, [1])

        # Deterministic overlapping-entry test: connection registered after scope 2
        # enters must NEVER be closed when scope 1 exits (atomic detach under lock).
        conn2 = Mock()
        entered = hdr.threading.Event()
        release_s2 = hdr.threading.Event()

        def scope2():
            with hdr._connection_scope():
                with hdr._pool_lock:
                    hdr._tracked_conns.add(conn2)
                entered.set()
                release_s2.wait(timeout=5)
                # Must still be open while scope 2 is active.
                conn2.close.assert_not_called()

        with hdr._connection_scope():
            t = hdr.threading.Thread(target=scope2)
            t.start()
            self.assertTrue(entered.wait(timeout=5))
        # Scope 1 has exited, scope 2 is still active -> conn2 must NOT be closed.
        conn2.close.assert_not_called()
        release_s2.set()
        t.join(timeout=5)
        conn2.close.assert_called_once()
