"""Offline checks for the HTTP reader and numerical comparisons."""

import io
import json
import struct
import unittest
from contextlib import redirect_stdout
from http.client import HTTPResponse, IncompleteRead
from unittest.mock import Mock, patch

import torch

from tensor_xray import inspect, verify_load, verify_merge
from tensor_xray.__main__ import main
from tensor_xray.runtime import _verify_values


def response(body, interval, *, status=206, tag="v1", encoding="identity", size=None):
    wire = (
        f"HTTP/1.1 {status} Test\r\n"
        f"Content-Range: bytes {interval}\r\n"
        f"Content-Length: {len(body) if size is None else size}\r\n"
        f"Content-Encoding: {encoding}\r\n"
        f'ETag: "{tag}"\r\n\r\n'
    ).encode()
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(wire + body)
    result = HTTPResponse(sock)
    result.begin()
    return result


class Transport(unittest.TestCase):
    url = "https://example.org/model.safetensors"
    prefix = struct.pack("<Q", 8)

    def test_ranges(self):
        replies = [
            response(self.prefix, "0-7/16"),
            response(b"{}      ", "8-15/16"),
        ]
        with patch("tensor_xray.header.urlopen", side_effect=replies) as get:
            self.assertEqual(inspect(self.url).bytes_read, 16)
        first, second = [call.args[0] for call in get.call_args_list]
        self.assertEqual(first.get_header("Range"), "bytes=0-7")
        self.assertEqual(second.get_header("Range"), "bytes=8-15")
        self.assertEqual(second.get_header("If-match"), '"v1"')

    def test_reject_bad_ranges(self):
        for reply in [
            response(self.prefix, "0-7/16", status=200),
            response(self.prefix, "1-8/16"),
            response(self.prefix, "0-7/16", encoding="gzip"),
            response(self.prefix, "0-7/16", size=9),
            response(self.prefix[:6], "0-7/16", size=8),
        ]:
            with patch("tensor_xray.header.urlopen", return_value=reply) as get:
                with self.assertRaises(ValueError):
                    inspect(self.url)
                get.assert_called_once()

    def test_case_insensitive_encoding_and_scheme(self):
        replies = [
            response(self.prefix, "0-7/16", encoding="Identity"),
            response(b"{}      ", "8-15/16", encoding="IDENTITY"),
        ]
        with patch("tensor_xray.header.urlopen", side_effect=replies):
            self.assertEqual(
                inspect("HTTPS://example.org/model.safetensors").bytes_read, 16
            )

    def test_changed_snapshot(self):
        for interval, tag in [("8-15/16", "v2"), ("8-15/17", "v1")]:
            replies = [
                response(self.prefix, "0-7/16"),
                response(b"{}      ", interval, tag=tag),
            ]
            with (
                patch("tensor_xray.header.urlopen", side_effect=replies),
                self.assertRaisesRegex(ValueError, "changed"),
            ):
                inspect(self.url)

    def test_interrupted_response_json(self):
        with (
            patch("sys.argv", ["txray", "inspect", self.url, "--json"]),
            patch("tensor_xray.header.urlopen", side_effect=IncompleteRead(b"")),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(main(), 2)
        self.assertEqual(json.loads(out.getvalue())["status"], "error")


class Numerical(unittest.TestCase):
    def test_invalid_tolerances(self):
        for value in [float("inf"), float("nan"), -1, True, False]:
            with self.assertRaisesRegex(ValueError, "Tolerances"):
                verify_load(torch.nn.Linear(1, 1), {}, rtol=value)
            with self.assertRaisesRegex(ValueError, "Tolerances"):
                verify_merge("a", "b", "c", scale=1, atol=value)

    def test_invalid_scale(self):
        for value in [0, -1, float("inf"), float("nan"), True, False]:
            with self.assertRaisesRegex(ValueError, "scale"):
                verify_merge("a", "b", "c", scale=value)

    def test_random_low_precision_merge_tolerances(self):
        torch.manual_seed(0)
        for dtype in [torch.float16, torch.bfloat16]:
            with self.subTest(dtype=dtype):
                w = torch.randn(64, 64, dtype=dtype)
                a = torch.randn(8, 64, dtype=dtype)
                b = torch.randn(64, 8, dtype=dtype)
                scale = 2.0
                merged_native = w + scale * (b @ a)
                merged_fp32 = (w.float() + scale * (b.float() @ a.float())).to(dtype)
                for candidate in (merged_native, merged_fp32):
                    issues = _verify_values(
                        {"w": w},
                        {"w": ("a", "b")},
                        {"w": w}.get,
                        {"a": a, "b": b}.get,
                        {"w": candidate}.get,
                        scale,
                        None,
                        None,
                    )
                    # Native BF16/FP16 merges may emit a rounding warning, never a hard error.
                    self.assertEqual([i for i in issues if i.severity == "error"], [])
                    if candidate is merged_fp32:
                        self.assertEqual(issues, [])
                    else:
                        self.assertTrue(all(i.code == "rounding" for i in issues))
                skipped = _verify_values(
                    {"w": w},
                    {"w": ("a", "b")},
                    {"w": w}.get,
                    {"a": a, "b": b}.get,
                    {"w": w}.get,
                    scale,
                    None,
                    None,
                )
                self.assertEqual(len(skipped), 1)
                self.assertEqual(skipped[0].metrics["update_ratio"], 0.0)
                self.assertIn("skipped", skipped[0].detail)

                # Wrong scale (e.g. rsLoRA alpha/sqrt(r) instead of alpha/r)
                wrong_scale = scale / (8**0.5)
                merged_wrong = (w.float() + wrong_scale * (b.float() @ a.float())).to(
                    dtype
                )
                bad = _verify_values(
                    {"w": w},
                    {"w": ("a", "b")},
                    {"w": w}.get,
                    {"a": a, "b": b}.get,
                    {"w": merged_wrong}.get,
                    scale,
                    None,
                    None,
                )
                self.assertEqual(len(bad), 1)
                self.assertIn("scale", bad[0].detail)

    def test_small_representable_skipped_merge_caught(self):
        for dtype, base_val, delta_val in [
            (torch.float16, 1.0, 2.0 * torch.finfo(torch.float16).eps),
            (torch.bfloat16, 1.0, 2.0 * torch.finfo(torch.bfloat16).eps),
            (torch.float16, 0.0, 5e-5),
            (torch.bfloat16, 0.0, 5e-4),
        ]:
            with self.subTest(dtype=dtype, base_val=base_val):
                w = torch.full((4, 4), base_val, dtype=dtype)
                a = torch.zeros(1, 4, dtype=dtype)
                b = torch.zeros(4, 1, dtype=dtype)
                a[0, 0] = 1.0
                b[0, 0] = delta_val
                expected = (w.float() + (b.float() @ a.float())).to(dtype)
                self.assertFalse(torch.equal(expected, w))
                skipped = _verify_values(
                    {"w": w},
                    {"w": ("a", "b")},
                    {"w": w}.get,
                    {"a": a, "b": b}.get,
                    {"w": w}.get,
                    1.0,
                    None,
                    None,
                )
                self.assertEqual(len(skipped), 1)
                self.assertEqual(skipped[0].code, "values")
                self.assertIn("identical to base", skipped[0].detail)
                # Control: actually merged passes.
                ok = _verify_values(
                    {"w": w},
                    {"w": ("a", "b")},
                    {"w": w}.get,
                    {"a": a, "b": b}.get,
                    {"w": expected}.get,
                    1.0,
                    None,
                    None,
                )
                self.assertEqual(ok, [])
                # Control: zero-update adapter where expected == base passes.
                zero_b = torch.zeros_like(b)
                zero_ok = _verify_values(
                    {"w": w},
                    {"w": ("a", "b")},
                    {"w": w}.get,
                    {"a": a, "b": zero_b}.get,
                    {"w": w}.get,
                    1.0,
                    None,
                    None,
                )
                self.assertEqual(zero_ok, [])

    def test_borderline_native_rounding_warns_not_errors(self):
        for dtype in [torch.float16, torch.bfloat16]:
            with self.subTest(dtype=dtype):
                eps = torch.finfo(dtype).eps
                w = torch.ones(4, 4, dtype=dtype)
                a = torch.zeros(1, 4, dtype=dtype)
                b = torch.zeros(4, 1, dtype=dtype)
                a[0, 0] = 1.0
                # 0.6 * eps: FP32 rounds 1.0 + 0.6*eps -> 1.0 + eps, native can round back to 1.0.
                b[0, 0] = 0.6 * eps
                expected = (w.float() + (b.float() @ a.float())).to(dtype)
                self.assertFalse(torch.equal(expected, w))
                issues = _verify_values(
                    {"w": w},
                    {"w": ("a", "b")},
                    {"w": w}.get,
                    {"a": a, "b": b}.get,
                    {"w": w}.get,
                    1.0,
                    None,
                    None,
                )
                self.assertEqual(len(issues), 1)
                self.assertEqual(issues[0].code, "rounding")
                self.assertEqual(issues[0].severity, "warning")
                # With explicit strict zero tolerance, must still hard-fail.
                strict_issues = _verify_values(
                    {"w": w},
                    {"w": ("a", "b")},
                    {"w": w}.get,
                    {"a": a, "b": b}.get,
                    {"w": w}.get,
                    1.0,
                    0.0,
                    0.0,
                )
                self.assertEqual(len(strict_issues), 1)
                self.assertEqual(strict_issues[0].severity, "error")

    def test_small_reversed_doubled_half_updates_caught(self):
        for dtype in [torch.float16, torch.bfloat16, torch.float32]:
            with self.subTest(dtype=dtype):
                # Choose an update small enough to sit inside full-weight rtol on BF16/FP16
                # yet clearly representable (reversed/doubled/half must all fail!).
                eps = torch.finfo(dtype).eps
                delta_mag = (
                    0.005
                    if dtype == torch.bfloat16
                    else (0.002 if dtype == torch.float16 else 1e-4)
                )
                if dtype in {torch.bfloat16, torch.float16}:
                    delta_mag = max(delta_mag, 2.0 * eps)
                w = torch.ones(4, 4, dtype=dtype)
                a = torch.zeros(1, 4, dtype=dtype)
                b = torch.zeros(4, 1, dtype=dtype)
                a[0, 0] = 1.0
                b[0, 0] = delta_mag
                delta = b.float() @ a.float()
                correct = (w.float() + delta).to(dtype)
                reversed_m = (w.float() - delta).to(dtype)
                doubled_m = (w.float() + 2.0 * delta).to(dtype)
                half_m = (w.float() + 0.5 * delta).to(dtype)

                self.assertEqual(
                    _verify_values(
                        {"w": w},
                        {"w": ("a", "b")},
                        {"w": w}.get,
                        {"a": a, "b": b}.get,
                        {"w": correct}.get,
                        1.0,
                        None,
                        None,
                    ),
                    [],
                )
                for label, bad_out in [
                    ("reversed", reversed_m),
                    ("doubled", doubled_m),
                    ("half", half_m),
                ]:
                    with self.subTest(case=label):
                        issues = _verify_values(
                            {"w": w},
                            {"w": ("a", "b")},
                            {"w": w}.get,
                            {"a": a, "b": b}.get,
                            {"w": bad_out}.get,
                            1.0,
                            None,
                            None,
                        )
                        self.assertEqual(len(issues), 1)
                        self.assertEqual(issues[0].code, "values")
                        self.assertEqual(issues[0].severity, "error")

    def test_spurious_change_when_expected_update_is_zero_caught(self):
        w = torch.ones(4, 4, dtype=torch.bfloat16)
        a = torch.zeros(1, 4, dtype=torch.bfloat16)
        b = torch.zeros(4, 1, dtype=torch.bfloat16)
        # Expected update is literally zero, but buggy output added +1 ULP (0.0078125).
        spurious = w.clone()
        spurious[0, 0] = 1.0 + torch.finfo(torch.bfloat16).eps
        issues = _verify_values(
            {"w": w},
            {"w": ("a", "b")},
            {"w": w}.get,
            {"a": a, "b": b}.get,
            {"w": spurious}.get,
            1.0,
            None,
            None,
        )
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].code, "values")
        self.assertEqual(issues[0].severity, "error")
        self.assertIn("expected update is zero", issues[0].detail)

    def test_compare_does_not_mutate_inputs_and_reports_exact_metrics(self):
        from tensor_xray.runtime import _compare

        for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
            with self.subTest(dtype=dtype):
                base = torch.ones((2, 2), dtype=dtype)
                expected = torch.full((2, 2), 2.0, dtype=dtype)
                actual = torch.full((2, 2), 3.0, dtype=dtype)
                base_orig = base.clone()
                exp_orig = expected.clone()
                act_orig = actual.clone()
                finding = _compare(
                    "w",
                    expected,
                    actual,
                    1e-5,
                    1e-6,
                    base_weight=base,
                    respect_explicit_tol=True,
                )
                self.assertIsNotNone(finding)
                self.assertTrue(torch.equal(base, base_orig))
                self.assertTrue(torch.equal(expected, exp_orig))
                self.assertTrue(torch.equal(actual, act_orig))
                self.assertAlmostEqual(finding.metrics["max_abs_diff"], 1.0, places=4)
                self.assertAlmostEqual(finding.metrics["max_rel_diff"], 0.5, places=4)
                self.assertAlmostEqual(finding.metrics["update_ratio"], 2.0, places=4)

    def test_partial_missing_updates_1_to_30_percent_caught(self):
        for dtype in [torch.float16, torch.bfloat16, torch.float32]:
            eps = torch.finfo(dtype).eps
            w = torch.ones((10, 10), dtype=dtype)
            # Uniform 2*eps update across every element (rank-1 outer product of ones).
            a = torch.full((1, 10), 1.0, dtype=dtype)
            b = torch.full((10, 1), 2.0 * eps, dtype=dtype)
            expected = (w.float() + (b.float() @ a.float())).to(dtype)
            for count_missing in [1, 5, 10, 20, 30]:
                with self.subTest(dtype=dtype, missing_pct=count_missing):
                    partial = expected.clone().view(-1)
                    partial[:count_missing] = w.view(-1)[:count_missing]
                    partial = partial.view(10, 10)
                    issues = _verify_values(
                        {"w": w},
                        {"w": ("a", "b")},
                        {"w": w}.get,
                        {"a": a, "b": b}.get,
                        {"w": partial}.get,
                        1.0,
                        None,
                        None,
                    )
                    self.assertEqual(len(issues), 1)
                    self.assertEqual(issues[0].code, "values")
                    self.assertEqual(issues[0].severity, "error")
                    self.assertAlmostEqual(
                        issues[0].metrics["lost_update_fraction"],
                        count_missing / 100.0,
                        places=4,
                    )

    def test_localized_doubled_and_reversed_1_to_10_percent_caught(self):
        for dtype in [torch.float16, torch.bfloat16, torch.float32]:
            eps = torch.finfo(dtype).eps
            w = torch.ones((10, 10), dtype=dtype)
            a = torch.full((1, 10), 1.0, dtype=dtype)
            b = torch.full((10, 1), 2.0 * eps, dtype=dtype)
            delta = b.float() @ a.float()
            expected = (w.float() + delta).to(dtype)
            for count_bad in [1, 5, 10]:
                for kind, factor, metric_key in [
                    ("doubled", 2.0, "overapplied_update_fraction"),
                    ("reversed", -1.0, "reversed_update_fraction"),
                ]:
                    with self.subTest(dtype=dtype, kind=kind, pct=count_bad):
                        cand = expected.clone().view(-1)
                        cand[:count_bad] = (
                            (w.float() + factor * delta).to(dtype).view(-1)[:count_bad]
                        )
                        cand = cand.view(10, 10)
                        issues = _verify_values(
                            {"w": w},
                            {"w": ("a", "b")},
                            {"w": w}.get,
                            {"a": a, "b": b}.get,
                            {"w": cand}.get,
                            1.0,
                            None,
                            None,
                        )
                        self.assertEqual(len(issues), 1)
                        self.assertEqual(issues[0].code, "values")
                        self.assertEqual(issues[0].severity, "error")
                        self.assertAlmostEqual(
                            issues[0].metrics[metric_key],
                            count_bad / 100.0,
                            places=4,
                        )

    def test_optimizer_orphan_and_duplicate_and_storage_alias(self):
        m = torch.nn.Linear(2, 2, bias=False)
        ghost = torch.nn.Parameter(torch.zeros(2, 2))
        opt = torch.optim.SGD([m.weight], lr=0.1)
        opt.state[ghost] = {"momentum_buffer": torch.zeros(2, 2)}
        state = {"weight": m.weight.detach().clone()}
        codes = [f.code for f in verify_load(m, state, opt)]
        self.assertIn("orphaned_optimizer_state", codes)

        dup_opt = torch.optim.SGD([m.weight], lr=0.1)
        dup_opt.param_groups.append({"params": [m.weight], "lr": 0.1})
        codes = [f.code for f in verify_load(m, state, dup_opt)]
        self.assertIn("duplicate_optimizer_param", codes)

        tied_m = torch.nn.Module()
        shared = torch.zeros(2)
        tied_m.a = torch.nn.Parameter(shared)
        tied_m.b = torch.nn.Parameter(shared.view(2))
        tied_issues = verify_load(
            tied_m, {"a": shared.clone(), "b": shared.clone()}, tied=[("a", "b")]
        )
        self.assertEqual(tied_issues[0].code, "untied")
        self.assertIn("share storage", tied_issues[0].detail)

        # Disjoint slices sharing only an underlying storage buffer must NOT claim shared storage.
        buf = torch.arange(6, dtype=torch.float32)
        disjoint_m = torch.nn.Module()
        disjoint_m.a = torch.nn.Parameter(buf[:3])
        disjoint_m.b = torch.nn.Parameter(buf[3:])
        disjoint_issues = verify_load(
            disjoint_m,
            {"a": buf[:3].clone(), "b": buf[3:].clone()},
            tied=[("a", "b")],
        )
        self.assertEqual(disjoint_issues[0].code, "untied")
        self.assertNotIn("share storage", disjoint_issues[0].detail)

    def test_verify_load_float8_buffer_and_trillion_params(self):
        if hasattr(torch, "float8_e4m3fn"):
            fm = torch.nn.Module()
            fm.register_buffer("q", torch.ones(2, 2, dtype=torch.float8_e4m3fn))
            self.assertEqual(
                verify_load(fm, {"q": torch.ones(2, 2, dtype=torch.float8_e4m3fn)}), []
            )
            mismatch = verify_load(
                fm, {"q": torch.zeros(2, 2, dtype=torch.float8_e4m3fn)}
            )
            self.assertEqual([(f.code, f.tensor) for f in mismatch], [("values", "q")])
            nan_fp8 = torch.full((2, 2), float("nan"), dtype=torch.float8_e4m3fn)
            nonfin = verify_load(fm, {"q": nan_fp8})
            self.assertEqual([(f.code, f.tensor) for f in nonfin], [("nonfinite", "q")])

        from tensor_xray.__main__ import _fmt_params

        self.assertEqual(_fmt_params(1_500_000_000_000), "1.50T")

    def test_fp32_equivalent_accumulation_orders_and_explicit_tol(self):
        torch.manual_seed(2026)
        for seed in range(20):
            torch.manual_seed(seed)
            w = torch.randn(32, 32, dtype=torch.float32)
            a = torch.randn(16, 32, dtype=torch.float32) * 0.1
            b = torch.randn(32, 16, dtype=torch.float32) * 0.1
            # Reversed rank summation order.
            rev = w + b.flip(1) @ a.flip(0)
            # Higher-precision intermediate accumulation.
            hi = (w.double() + (b.double() @ a.double())).float()
            for candidate in (rev, hi):
                self.assertEqual(
                    _verify_values(
                        {"w": w},
                        {"w": ("a", "b")},
                        {"w": w}.get,
                        {"a": a, "b": b}.get,
                        {"w": candidate}.get,
                        1.0,
                        None,
                        None,
                    ),
                    [],
                )
        # Explicit non-zero tolerance must be honored without overriding allclose.
        w = torch.ones((4, 4), dtype=torch.float32)
        a = torch.full((1, 4), 1.0, dtype=torch.float32)
        b = torch.full((4, 1), 2e-6, dtype=torch.float32)
        self.assertEqual(
            _verify_values(
                {"w": w},
                {"w": ("a", "b")},
                {"w": w}.get,
                {"a": a, "b": b}.get,
                {"w": w}.get,
                1.0,
                1e-3,
                1e-3,
            ),
            [],
        )

    def test_large_finite_values_produce_strict_json_metrics(self):
        import io
        import json
        from contextlib import redirect_stdout

        from tensor_xray.__main__ import render
        from tensor_xray.runtime import _compare

        for dtype, val in [(torch.float32, 1e30), (torch.float64, 1e250)]:
            with self.subTest(dtype=dtype):
                base = torch.full((2, 2), val, dtype=dtype)
                expected = torch.full((2, 2), val * 1.5, dtype=dtype)
                actual = torch.full((2, 2), val * 3.0, dtype=dtype)
                finding = _compare(
                    "w",
                    expected,
                    actual,
                    1e-5,
                    1e-6,
                    base_weight=base,
                    respect_explicit_tol=True,
                )
                self.assertIsNotNone(finding)
                with redirect_stdout(io.StringIO()) as out:
                    render(
                        {
                            "status": "issues",
                            "scope": "test",
                            "findings": [finding.to_dict()],
                        },
                        True,
                    )
                parsed = json.loads(
                    out.getvalue(),
                    parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
                )
                self.assertEqual(parsed["status"], "issues")
                self.assertEqual(parsed["findings"][0]["metrics"]["update_ratio"], 4.0)

        # Explicitly sanitize injected Infinity in render() -> null (strict JSON).
        with redirect_stdout(io.StringIO()) as out:
            render(
                {
                    "status": "issues",
                    "scope": "test",
                    "findings": [
                        {
                            "code": "values",
                            "tensor": "w",
                            "detail": "overflow",
                            "metrics": {"update_ratio": float("inf")},
                        }
                    ],
                },
                True,
            )
        parsed = json.loads(
            out.getvalue(),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
        )
        self.assertIsNone(parsed["findings"][0]["metrics"]["update_ratio"])

    def test_localized_half_applied_and_partial_tolerance_overrides(self):
        for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
            eps = torch.finfo(dtype).eps
            w = torch.ones((10, 10), dtype=dtype)
            a = torch.full((1, 10), 1.0, dtype=dtype)
            b = torch.full((10, 1), 4.0 * eps, dtype=dtype)
            delta = b.double() @ a.double()
            expected = (w.double() + delta).to(dtype)
            for count_bad in [1, 10, 20]:
                with self.subTest(dtype=dtype, pct=count_bad):
                    cand = expected.clone().view(-1)
                    cand[:count_bad] = (
                        (w.double() + 0.5 * delta).to(dtype).view(-1)[:count_bad]
                    )
                    cand = cand.view(10, 10)
                    issues = _verify_values(
                        {"w": w},
                        {"w": ("a", "b")},
                        {"w": w}.get,
                        {"a": a, "b": b}.get,
                        {"w": cand}.get,
                        1.0,
                        None,
                        None,
                    )
                    self.assertEqual(len(issues), 1)
                    self.assertEqual(issues[0].code, "values")
                    self.assertEqual(issues[0].severity, "error")
                    self.assertAlmostEqual(
                        issues[0].metrics["underapplied_update_fraction"],
                        count_bad / 100.0,
                        places=4,
                    )
            # Supplying only ONE tolerance (atol=0 or rtol=0) must NOT disable delta checks.
            b2 = torch.full((10, 1), 2.0 * eps, dtype=dtype)
            for r_ov, a_ov in [(None, 0.0), (0.0, None)]:
                with self.subTest(dtype=dtype, rtol=r_ov, atol=a_ov):
                    skipped = _verify_values(
                        {"w": w},
                        {"w": ("a", "b")},
                        {"w": w}.get,
                        {"a": a, "b": b2}.get,
                        {"w": w}.get,
                        1.0,
                        r_ov,
                        a_ov,
                    )
                    self.assertEqual(len(skipped), 1)
                    self.assertEqual(skipped[0].code, "values")
                    self.assertEqual(skipped[0].severity, "error")

    def test_verify_load_extra_state_sparse_quantized_and_complex(self):
        import warnings

        # 1. Non-tensor extra state (dict) must not crash with AttributeError.
        class WithExtraState(torch.nn.Module):
            def __init__(self, data):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(2, 2))
                self._extra = data

            def get_extra_state(self):
                return self._extra

            def set_extra_state(self, state):
                self._extra = state

        em = WithExtraState({"step": 1})
        snap_ok = {"w": em.w.detach().clone(), "_extra_state": {"step": 1}}
        issues_extra = verify_load(em, snap_ok)
        self.assertEqual(
            [(i.code, i.severity) for i in issues_extra],
            [("unsupported_state", "warning")],
        )
        snap_mismatch = {"w": em.w.detach().clone(), "_extra_state": [1]}
        self.assertEqual(verify_load(em, snap_mismatch)[0].code, "layout")

        # 2. Sparse COO buffer must not crash with NotImplementedError.
        sm = torch.nn.Module()
        sp = torch.sparse_coo_tensor(
            torch.tensor([[0, 1], [1, 0]]), torch.tensor([1.0, 2.0]), (2, 2)
        ).coalesce()
        sm.register_buffer("sp", sp)
        issues_sp = verify_load(sm, {"sp": sp.clone()})
        self.assertEqual(
            [(i.code, i.severity) for i in issues_sp],
            [("unsupported_layout", "warning")],
        )

        # 3. Quantized qint8 buffer must not crash on torch.isfinite.
        qm = torch.nn.Module()
        qt = torch.quantize_per_tensor(torch.ones(2, 2), 0.1, 0, torch.qint8)
        qm.register_buffer("q", qt)
        issues_q = verify_load(qm, {"q": qt.clone()})
        self.assertEqual(
            [(i.code, i.severity) for i in issues_q],
            [("unsupported_quantized", "warning")],
        )

        # 4. Complex tensor diagnostics must preserve imaginary component with zero ComplexWarning.
        cm = torch.nn.Module()
        cm.register_buffer("c", torch.tensor([1.0 + 2.0j], dtype=torch.complex64))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            issues_c = verify_load(
                cm, {"c": torch.tensor([1.0 + 1.0j], dtype=torch.complex64)}
            )
        self.assertEqual(len(issues_c), 1)
        self.assertEqual(issues_c[0].code, "values")
        self.assertAlmostEqual(issues_c[0].metrics["max_abs_diff"], 1.0, places=4)
        self.assertAlmostEqual(issues_c[0].metrics["max_rel_diff"], 0.7071, places=3)
        self.assertEqual(issues_c[0].metrics["mismatched_pct"], 100.0)
        self.assertFalse(
            any("complex" in str(w.message).lower() for w in caught),
            f"Unexpected complex warning: {[str(w.message) for w in caught]}",
        )

        # 5. NestedTensor must not crash accessing .shape.
        if hasattr(torch, "nested") and hasattr(torch.nested, "nested_tensor"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                nt = torch.nested.nested_tensor([torch.ones(2, 2), torch.ones(3, 2)])
            nm = torch.nn.Module()
            nm.register_buffer("nt", nt)
            issues_nt = verify_load(nm, {"nt": nt})
            self.assertEqual(
                [(i.code, i.severity) for i in issues_nt],
                [("unsupported_layout", "warning")],
            )

        # 6. Uninitialized LazyLinear / LazyBatchNorm1d / checkpoint parameter must not crash.
        ll = torch.nn.LazyLinear(4)
        issues_ll = verify_load(
            ll, {"weight": torch.ones(4, 2), "bias": torch.zeros(4)}
        )
        self.assertEqual(
            {(i.code, i.tensor, i.severity) for i in issues_ll},
            {
                ("uninitialized", "weight", "error"),
                ("uninitialized", "bias", "error"),
            },
        )
        # Uninitialized on BOTH sides returns warning.
        ll2 = torch.nn.LazyLinear(4)
        both_lazy = verify_load(ll, ll2.state_dict())
        self.assertEqual(
            {(i.code, i.severity) for i in both_lazy},
            {("uninitialized", "warning")},
        )
        lbn = torch.nn.LazyBatchNorm1d()
        issues_lbn = verify_load(lbn, lbn.state_dict())
        self.assertTrue(
            issues_lbn and all(i.code == "uninitialized" for i in issues_lbn)
        )

    def test_tied_parameters_lazy_sparse_empty_meta_and_shared_storage(self):
        import warnings

        # 1. Genuine tied parameters -> clean [].
        m_ok = torch.nn.Module()
        m_ok.a = m_ok.b = torch.nn.Parameter(torch.ones(2, 2))
        self.assertEqual(verify_load(m_ok, m_ok.state_dict(), tied=[("a", "b")]), [])

        # 2. Distinct Parameters sharing real storage -> reports "share storage".
        m_alias = torch.nn.Module()
        base_t = torch.ones(2, 2)
        m_alias.a = torch.nn.Parameter(base_t)
        m_alias.b = torch.nn.Parameter(base_t.view(2, 2))
        alias_issues = verify_load(m_alias, m_alias.state_dict(), tied=[("a", "b")])
        self.assertEqual(alias_issues[0].code, "untied")
        self.assertIn("share storage", alias_issues[0].detail)

        # 3. Two independent empty Parameters -> MUST NOT claim "share storage".
        m_empty = torch.nn.Module()
        m_empty.a = torch.nn.Parameter(torch.empty(0, 2))
        m_empty.b = torch.nn.Parameter(torch.empty(0, 2))
        empty_issues = verify_load(m_empty, m_empty.state_dict(), tied=[("a", "b")])
        self.assertEqual(empty_issues[0].code, "untied")
        self.assertNotIn("share storage", empty_issues[0].detail)

        # 4. Two independent meta Parameters -> MUST NOT claim "share storage".
        m_meta = torch.nn.Module()
        m_meta.a = torch.nn.Parameter(torch.empty(2, 2, device="meta"))
        m_meta.b = torch.nn.Parameter(torch.empty(2, 2, device="meta"))
        meta_issues = [
            f
            for f in verify_load(m_meta, m_meta.state_dict(), tied=[("a", "b")])
            if f.code == "untied"
        ]
        self.assertEqual(len(meta_issues), 1)
        self.assertNotIn("share storage", meta_issues[0].detail)
        self.assertIn("meta-device", meta_issues[0].detail)

        # 5. Two uninitialized lazy Parameters & mixed (one init, one lazy) -> no RuntimeError.
        m_lazy2 = torch.nn.Module()
        m_lazy2.a = torch.nn.UninitializedParameter()
        m_lazy2.b = torch.nn.UninitializedParameter()
        lazy2_untied = [
            f
            for f in verify_load(
                m_lazy2, {"a": m_lazy2.a, "b": m_lazy2.b}, tied=[("a", "b")]
            )
            if f.code == "untied"
        ]
        self.assertEqual(len(lazy2_untied), 1)
        self.assertIn("lazy", lazy2_untied[0].detail)

        m_lazy_mix = torch.nn.Module()
        m_lazy_mix.a = torch.nn.Parameter(torch.ones(2, 2))
        m_lazy_mix.b = torch.nn.UninitializedParameter()
        mix_untied = [
            f
            for f in verify_load(
                m_lazy_mix,
                {"a": m_lazy_mix.a.detach().clone(), "b": m_lazy_mix.b},
                tied=[("a", "b")],
            )
            if f.code == "untied"
        ]
        self.assertEqual(len(mix_untied), 1)
        self.assertIn("lazy", mix_untied[0].detail)

        # 6. Sparse tied Parameters -> no RuntimeError ("data pointer of Tensor that doesn't have storage").
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sp_a = torch.sparse_coo_tensor(
                torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2)
            ).coalesce()
            sp_b = torch.sparse_coo_tensor(
                torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2)
            ).coalesce()
        m_sp = torch.nn.Module()
        m_sp.a = torch.nn.Parameter(sp_a, requires_grad=False)
        m_sp.b = torch.nn.Parameter(sp_b, requires_grad=False)
        sp_untied = [
            f
            for f in verify_load(m_sp, m_sp.state_dict(), tied=[("a", "b")])
            if f.code == "untied"
        ]
        self.assertEqual(len(sp_untied), 1)
        self.assertIn("non-strided", sp_untied[0].detail)

    def test_rectangular_merge(self):
        for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
            with self.subTest(dtype=dtype):
                w = torch.zeros(2, 3, dtype=dtype)
                base = {"w": w, "bias": torch.zeros(2)}
                a = torch.tensor([[1, 2, 3]], dtype=dtype)
                b = torch.tensor([[2], [-4]], dtype=dtype)
                correct = torch.tensor([[1, 2, 3], [-2, -4, -6]], dtype=dtype)
                for output, bias, expected in [
                    (correct, 0, []),
                    (w, 0, ["w"]),
                    (correct, 1e-7, ["bias"]),
                ]:
                    issues = _verify_values(
                        base,
                        {"w": ("a", "b")},
                        base.get,
                        {"a": a, "b": b}.get,
                        {"w": output, "bias": torch.full((2,), float(bias))}.get,
                        0.5,
                        1e-5,
                        1e-6,
                    )
                    self.assertEqual([i.tensor for i in issues], expected)
