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

    def test_overlapping_pattern_precedence_and_saved_modules_and_bias(self) -> None:
        # Matches PEFT 0.15.2 get_pattern_key() first-match insertion order.
        for alpha_pattern, expected_scale in [
            ({"proj": 4, "zblock.proj": 8}, 2.0),
            ({"zblock.proj": 8, "proj": 4}, 4.0),
        ]:
            for use_rslora in (False, True):
                with (
                    self.subTest(alpha_pattern=alpha_pattern, use_rslora=use_rslora),
                    tempfile.TemporaryDirectory() as directory,
                    torch.random.fork_rng(devices=[]),
                ):
                    root = Path(directory)
                    base = root / "base.safetensors"
                    merged = root / "merged.safetensors"
                    doubled = root / "doubled.safetensors"
                    adapter_dir = root / "adapter"
                    adapter = adapter_dir / "adapter_model.safetensors"
                    torch.manual_seed(0)

                    class Block(torch.nn.Module):
                        def __init__(self) -> None:
                            super().__init__()
                            self.proj = torch.nn.Linear(4, 4, bias=False)

                    class Host(torch.nn.Module):
                        def __init__(self) -> None:
                            super().__init__()
                            self.zblock = Block()

                    model = Host()
                    orig_state = {
                        k: v.detach().clone() for k, v in model.state_dict().items()
                    }
                    save_file(orig_state, base)
                    cfg = LoraConfig(
                        r=2,
                        lora_alpha=2,
                        use_rslora=use_rslora,
                        target_modules=["proj"],
                        alpha_pattern=alpha_pattern,
                    )
                    wrapped = get_peft_model(model, cfg)
                    with torch.no_grad():
                        wrapped.base_model.model.zblock.proj.lora_B[
                            "default"
                        ].weight.fill_(0.5)
                    wrapped.save_pretrained(adapter_dir, safe_serialization=True)

                    # Reload into an independent copy just like real users do.
                    from peft import PeftModel

                    fresh = Host()
                    fresh.load_state_dict(orig_state)
                    reloaded = PeftModel.from_pretrained(fresh, adapter_dir)
                    merged_state = reloaded.merge_and_unload().state_dict()
                    save_file(merged_state, merged)

                    # Valid merge matches saved config precedence AND warns about conflicting patterns.
                    ok = verify_merge(base, adapter, merged)
                    self.assertEqual([i for i in ok if i.severity == "error"], [])
                    self.assertTrue(
                        any(
                            i.code == "ambiguous_pattern" and i.severity == "warning"
                            for i in ok
                        ),
                        f"Expected ambiguous_pattern warning for {alpha_pattern}, got {ok}",
                    )
                    # Explicit scale disambiguates alpha_pattern conflict.
                    disambig = verify_merge(
                        base,
                        adapter,
                        merged,
                        scale=expected_scale
                        if expected_scale == 2.0
                        else (2.0 / (2.0**0.5) if use_rslora else 2.0),
                    )
                    self.assertFalse(
                        any(
                            i.code == "ambiguous_pattern"
                            and "alpha_pattern" in i.detail
                            for i in disambig
                        )
                    )

                    # Intentionally doubled LoRA update must ALWAYS be rejected!
                    bad_state = {
                        k: (
                            orig_state[k] + 2.0 * (v - orig_state[k])
                            if k == "zblock.proj.weight"
                            else v
                        )
                        for k, v in merged_state.items()
                    }
                    save_file(bad_state, doubled)
                    bad = verify_merge(base, adapter, doubled)
                    self.assertTrue(
                        any(i.severity == "error" and i.code == "values" for i in bad),
                        f"Expected error for doubled merge with {alpha_pattern} (use_rslora={use_rslora}, exp={expected_scale})",
                    )

        # Overlapping rank_pattern ordering
        with (
            tempfile.TemporaryDirectory() as directory,
            torch.random.fork_rng(devices=[]),
        ):
            root = Path(directory)
            base = root / "base.safetensors"
            adapter_dir = root / "adapter"
            adapter = adapter_dir / "adapter_model.safetensors"
            model = torch.nn.Module()
            model.zblock = torch.nn.Module()
            model.zblock.proj = torch.nn.Linear(4, 4, bias=False)
            save_file(model.state_dict(), base)
            cfg = LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=["proj"],
                rank_pattern={"proj": 4, "zblock.proj": 8},
            )
            wrapped = get_peft_model(model, cfg)
            wrapped.save_pretrained(adapter_dir, safe_serialization=True)
            parsed = discover_adapter_config(adapter)
            self.assertIsNotNone(parsed)
            assert parsed is not None
            self.assertEqual(parsed.expected_rank("base_model.model.zblock.proj"), 4)
            rank_findings = check_lora(inspect(base), inspect(adapter), config=parsed)
            self.assertEqual([i for i in rank_findings if i.severity == "error"], [])
            self.assertTrue(any(i.code == "ambiguous_pattern" for i in rank_findings))

        # Real PEFT modules_to_save and bias="all" with modified trainable parameters:
        # - Correct merge must pass cleanly (0 errors, 0 warnings).
        # - Omitting trained head/bias updates must FAIL with values errors.
        for label, kw, expected_code, changed_keys in [
            (
                "modules_to_save",
                {
                    "r": 2,
                    "lora_alpha": 4,
                    "target_modules": ["proj"],
                    "modules_to_save": ["head"],
                },
                "modules_to_save",
                {"head.weight", "head.bias"},
            ),
            (
                "bias_all",
                {"r": 2, "lora_alpha": 4, "target_modules": ["proj"], "bias": "all"},
                "bias_override",
                {"head.bias", "proj.bias"},
            ),
        ]:
            for seed in (0, 1, 2):
                with (
                    self.subTest(peft_feature=label, seed=seed),
                    tempfile.TemporaryDirectory() as directory,
                    torch.random.fork_rng(devices=[]),
                ):
                    torch.manual_seed(seed)
                    root = Path(directory)
                    base = root / "base.safetensors"
                    merged = root / "merged.safetensors"
                    omitted = root / "omitted.safetensors"
                    adapter_dir = root / "adapter"
                    adapter = adapter_dir / "adapter_model.safetensors"
                    m = torch.nn.Module()
                    m.proj = torch.nn.Linear(4, 4, bias=True)
                    m.head = torch.nn.Linear(4, 2, bias=True)
                    orig_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
                    save_file(orig_sd, base)
                    w = get_peft_model(m, LoraConfig(**kw))
                    with torch.no_grad():
                        for pname, param in w.named_parameters():
                            if param.requires_grad:
                                param.add_(0.25 if "lora_" not in pname else 0.3)
                    w.save_pretrained(adapter_dir, safe_serialization=True)
                    parsed = discover_adapter_config(adapter)
                    findings = check_lora(
                        inspect(base), inspect(adapter), config=parsed
                    )
                    self.assertTrue(
                        any(
                            i.code == expected_code and i.severity == "warning"
                            for i in findings
                        ),
                        f"Expected {expected_code} warning for {label}, got {findings}",
                    )
                    from peft import PeftModel

                    m2 = torch.nn.Module()
                    m2.proj = torch.nn.Linear(4, 4, bias=True)
                    m2.head = torch.nn.Linear(4, 2, bias=True)
                    m2.load_state_dict(orig_sd)
                    merged_sd = (
                        PeftModel.from_pretrained(m2, adapter_dir)
                        .merge_and_unload()
                        .state_dict()
                    )
                    save_file(merged_sd, merged)
                    self.assertEqual(verify_merge(base, adapter, merged), [])

                    # Omit trained head/bias updates while keeping merged LoRA proj.weight.
                    omitted_sd = {
                        k: (orig_sd[k] if k in changed_keys else v)
                        for k, v in merged_sd.items()
                    }
                    save_file(omitted_sd, omitted)
                    bad = verify_merge(base, adapter, omitted)
                    self.assertEqual(
                        {(i.code, i.tensor, i.severity) for i in bad},
                        {("values", k, "error") for k in changed_keys},
                    )

    def test_nested_heads_combined_bias_and_incomplete_adapters(self) -> None:
        from peft import PeftModel
        from safetensors import safe_open

        class NestedModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(4, 4, bias=True)
                self.head = torch.nn.Sequential(
                    torch.nn.Linear(4, 3, bias=True),
                    torch.nn.Linear(3, 2, bias=True),
                )

        class FlatModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(4, 4, bias=True)
                self.head = torch.nn.Linear(4, 2, bias=True)

        cases = [
            (
                "nested_head",
                NestedModel,
                {
                    "r": 2,
                    "lora_alpha": 4,
                    "target_modules": ["proj"],
                    "modules_to_save": ["head"],
                },
                {"head.0.weight", "head.0.bias", "head.1.weight", "head.1.bias"},
            ),
            (
                "combined_flat_bias_all",
                FlatModel,
                {
                    "r": 2,
                    "lora_alpha": 4,
                    "target_modules": ["proj"],
                    "modules_to_save": ["head"],
                    "bias": "all",
                },
                {"head.weight", "head.bias", "proj.bias"},
            ),
            (
                "combined_nested_bias_all",
                NestedModel,
                {
                    "r": 2,
                    "lora_alpha": 4,
                    "target_modules": ["proj"],
                    "modules_to_save": ["head"],
                    "bias": "all",
                },
                {
                    "head.0.weight",
                    "head.0.bias",
                    "head.1.weight",
                    "head.1.bias",
                    "proj.bias",
                },
            ),
        ]
        for label, cls, kw, changed_keys in cases:
            with (
                self.subTest(case=label),
                tempfile.TemporaryDirectory() as directory,
                torch.random.fork_rng(devices=[]),
            ):
                torch.manual_seed(0)
                root = Path(directory)
                base = root / "base.safetensors"
                merged = root / "merged.safetensors"
                omitted = root / "omitted.safetensors"
                adapter_dir = root / "adapter"
                adapter = adapter_dir / "adapter_model.safetensors"

                m = cls()
                orig_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
                save_file(orig_sd, base)
                w = get_peft_model(m, LoraConfig(**kw))
                with torch.no_grad():
                    for pname, param in w.named_parameters():
                        if param.requires_grad:
                            param.add_(0.25 if "lora_" not in pname else 0.3)
                w.save_pretrained(adapter_dir, safe_serialization=True)

                m2 = cls()
                m2.load_state_dict(orig_sd)
                merged_sd = (
                    PeftModel.from_pretrained(m2, adapter_dir)
                    .merge_and_unload()
                    .state_dict()
                )
                save_file(merged_sd, merged)
                self.assertEqual(verify_merge(base, adapter, merged), [])

                omitted_sd = {
                    k: (orig_sd[k] if k in changed_keys else v)
                    for k, v in merged_sd.items()
                }
                save_file(omitted_sd, omitted)
                bad = verify_merge(base, adapter, omitted)
                self.assertEqual(
                    {(i.code, i.tensor, i.severity) for i in bad},
                    {("values", k, "error") for k in changed_keys},
                )

                # Strip one trained tensor (and any .modules_to_save. alias) from adapter:
                # must fail loudly with incomplete_adapter error!
                with safe_open(str(adapter), framework="pt") as f:
                    ad_sd = {k: f.get_tensor(k) for k in tuple(f.keys())}
                drop_key = next(
                    k
                    for k in sorted(ad_sd)
                    if "lora_" not in k
                    and ".original_module." not in k
                    and ".modules_to_save." not in k
                )
                drop_suffix = drop_key.removeprefix("base_model.model.head.")
                del ad_sd[drop_key]
                for alias_key in list(ad_sd):
                    if (
                        alias_key
                        == f"base_model.model.head.modules_to_save.{drop_suffix}"
                    ):
                        del ad_sd[alias_key]
                trunc_dir = root / "trunc_adapter"
                trunc_dir.mkdir()
                save_file(ad_sd, str(trunc_dir / "adapter_model.safetensors"))
                (trunc_dir / "adapter_config.json").write_bytes(
                    (adapter_dir / "adapter_config.json").read_bytes()
                )
                incomplete = verify_merge(base, trunc_dir, merged)
                self.assertTrue(
                    any(
                        i.code == "incomplete_adapter" and i.severity == "error"
                        for i in incomplete
                    ),
                    f"Expected incomplete_adapter error for {label} after dropping {drop_key}, got {incomplete}",
                )

                # When a .modules_to_save. wrapper alias exists, corrupting it must fail loudly!
                if label == "combined_flat_bias_all":
                    with safe_open(str(adapter), framework="pt") as f:
                        alias_sd = {k: f.get_tensor(k) for k in tuple(f.keys())}
                    alias_sd["base_model.model.head.modules_to_save.bias"] = (
                        alias_sd["base_model.model.head.modules_to_save.bias"] + 5.0
                    )
                    bad_alias_dir = root / "bad_alias_adapter"
                    bad_alias_dir.mkdir()
                    save_file(
                        alias_sd, str(bad_alias_dir / "adapter_model.safetensors")
                    )
                    (bad_alias_dir / "adapter_config.json").write_bytes(
                        (adapter_dir / "adapter_config.json").read_bytes()
                    )
                    alias_issues = verify_merge(base, bad_alias_dir, merged)
                    self.assertTrue(
                        any(
                            i.code == "values"
                            and i.severity == "error"
                            and "alias" in i.detail.lower()
                            for i in alias_issues
                        ),
                        f"Expected alias mismatch error, got {alias_issues}",
                    )

    def test_nested_numbered_container_matches_peft(self) -> None:
        from peft import PeftModel

        class Unit(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(4, 4, bias=False)

        class Layer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.units = torch.nn.ModuleList([Unit(), Unit()])

        class EncoderModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = torch.nn.Module()
                self.encoder.layers = torch.nn.ModuleList([Layer()])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.safetensors"
            merged = root / "merged.safetensors"
            adapter_dir = root / "adapter"
            adapter = adapter_dir / "adapter_model.safetensors"
            torch.manual_seed(0)
            m = EncoderModel()
            orig_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
            save_file(orig_sd, base)
            w = get_peft_model(
                m,
                LoraConfig(
                    r=2,
                    lora_alpha=4,
                    target_modules=["proj"],
                    layers_to_transform=[1],
                ),
            )
            with torch.no_grad():
                for n, p in w.named_parameters():
                    if "lora_B" in n:
                        p.fill_(0.5)
            w.save_pretrained(adapter_dir, safe_serialization=True)
            m2 = EncoderModel()
            m2.load_state_dict(orig_sd)
            merged_sd = (
                PeftModel.from_pretrained(m2, adapter_dir)
                .merge_and_unload()
                .state_dict()
            )
            save_file(merged_sd, merged)
            self.assertEqual(verify_merge(base, adapter, merged), [])
