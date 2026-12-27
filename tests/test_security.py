"""Security regression tests: ReDoS, bignum shape DoS, BiDi escaping, keep-alive drain."""

from __future__ import annotations

import json
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tensor_xray import AdapterConfig, inspect, load_adapter_config
from tensor_xray.__main__ import _safe_text
from tensor_xray.config import _is_safe_regex
from tensor_xray.header import _DRAIN_LIMIT, _drain_and_close


class Security(unittest.TestCase):
    def test_redos_patterns_rejected_and_valid_peft_regex_allowed(self):
        for bad in [
            "(a+)+$",
            "(a*)*$",
            "(a|a?)+$",
            "(a|aa)+$",
            "((a)+)+$",
            r".*a.*a.*a.*a.*a.*a.*a.*a.*a.*a.*b",
            r"a+a+a+a+a+a+a+a+a+a+b",
            r"a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a+b",
            r"(a)\1+b",
            r"(?=(a+))\1+b",
            r"zblock\.proj(?#comment)",
            r".*.*.*.*b",
            r"a+a+a+a+b",
            r"a{1,100}a{1,100}a{1,100}a{1,100}b",
            "(.*a){20}",
            "a" * 300,
            r"x{101}",
        ]:
            with self.subTest(bad=bad):
                self.assertFalse(_is_safe_regex(bad))
        for good in [
            r".*layers\.\d+\.self_attn\.q_proj",
            r"decoder\.layers\.[0-9]+\.fc1",
            r"(q_proj|v_proj)",
            r"layers\.(?:0|1|2)\.q_proj",
            "q_proj",
        ]:
            with self.subTest(good=good):
                self.assertTrue(_is_safe_regex(good))

        # Direct AdapterConfig bypass also skips unsafe regexes without hanging CPU.
        for bad_pat in ["(a+)+$", "(a|a?)+$", "(a|aa)+$"]:
            cfg = AdapterConfig(rank_pattern={bad_pat: 4})
            t0 = time.perf_counter()
            self.assertIsNone(cfg.expected_rank("a" * 40 + "!"))
            self.assertLess(time.perf_counter() - t0, 0.2)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adapter_config.json"
            p.write_text(
                json.dumps({"r": 8, "lora_alpha": 16, "rank_pattern": {"(a|a?)+$": 4}}),
                encoding="utf8",
            )
            with self.assertRaisesRegex(ValueError, "unsafe regex"):
                load_adapter_config(p)

    def test_bignum_shape_product_rejected_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bomb.safetensors"
            header = json.dumps(
                {
                    "huge": {
                        "dtype": "F32",
                        "shape": [2**62] * 128,
                        "data_offsets": [0, 4],
                    }
                }
            ).encode("utf8")
            p.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00")
            t0 = time.perf_counter()
            with self.assertRaisesRegex(ValueError, "shape|range"):
                inspect(p)
            self.assertLess(time.perf_counter() - t0, 0.5)

    def test_unicode_bidi_and_control_chars_escaped(self):
        raw = "safe\x1b[31m\x7f\x9b\u202e\u2066\u200fend"
        escaped = _safe_text(raw)
        for ch in ("\x1b", "\x7f", "\x9b", "\u202e", "\u2066", "\u200f"):
            self.assertNotIn(ch, escaped)
        self.assertIn("\\x1b", escaped)
        self.assertIn("\\u202e", escaped)
        self.assertIn("\\u2066", escaped)

    def test_truncated_drain_evicts_pooled_connection(self):
        resp = Mock()
        resp.read.return_value = b"x" * (_DRAIN_LIMIT + 1)
        resp.will_close = False
        resp._txray_pool_key = ("https", "example.org", 443)
        with patch("tensor_xray.header._close_pooled") as close_mock:
            _drain_and_close(resp)
            resp.close.assert_called_once()
            close_mock.assert_called_once_with(("https", "example.org", 443))

        resp_small = Mock()
        resp_small.read.return_value = b"ok"
        resp_small.will_close = False
        resp_small._txray_pool_key = ("https", "example.org", 443)
        with patch("tensor_xray.header._close_pooled") as close_mock:
            _drain_and_close(resp_small)
            resp_small.close.assert_called_once()
            close_mock.assert_not_called()

    def test_auth_token_never_leaks_to_lookalike_or_http(self):
        from tensor_xray.header import _abort_response, _auth_headers, is_url

        with patch.dict("os.environ", {"HF_TOKEN": "dummy_test_token"}, clear=False):
            self.assertNotIn(
                "Authorization",
                _auth_headers("https://huggingface.co.evil.example/model.safetensors"),
            )
            self.assertNotIn(
                "Authorization",
                _auth_headers(
                    "http://huggingface.co/org/repo/resolve/main/m.safetensors"
                ),
            )
            injected = "https://huggingface.co/org/repo/resolve/main/m.safetensors\r\nX-Inject: 1"
            self.assertFalse(is_url(injected))
            self.assertNotIn("Authorization", _auth_headers(injected))
            self.assertFalse(is_url("https://huggingface.co/x\x85foo"))
            self.assertNotIn(
                "Authorization",
                _auth_headers(
                    "https://huggingface.co:8443/org/repo/resolve/main/m.safetensors"
                ),
            )
            self.assertNotIn(
                "Authorization",
                _auth_headers(
                    "https://user:pass@huggingface.co/org/repo/resolve/main/m.safetensors"
                ),
            )
            self.assertIn(
                "Authorization",
                _auth_headers(
                    "https://huggingface.co:443/org/repo/resolve/main/m.safetensors"
                ),
            )
            self.assertIn(
                "Authorization",
                _auth_headers(
                    "https://huggingface.co/org/repo/resolve/main/m.safetensors"
                ),
            )

        resp = Mock()
        resp._txray_pool_key = ("https", "example.org", 443)
        with patch("tensor_xray.header._close_pooled") as close_mock:
            _abort_response(resp)
            resp.close.assert_called_once()
            close_mock.assert_called_once_with(("https", "example.org", 443))

    def test_signed_url_redacted_and_crlf_redirect_rejected(self):
        from tensor_xray.header import _pooled_request, _redact_url

        self.assertEqual(
            _redact_url(
                "https://user:pass@example.org:8443/path?X-Amz-Signature=SEC#f"
            ),
            "https://example.org:8443/path",
        )
        self.assertEqual(
            _redact_url("https://huggingface.co:abc/a?token=SECRET"), "<invalid-url>"
        )
        with self.assertRaisesRegex(ValueError, "Invalid Hugging Face shorthand"):
            from tensor_xray.header import resolve_source

            resolve_source("hf:org/repo\n")
        # load_adapter_config error must never leak query-string signatures.
        resp_gz = Mock()
        resp_gz.status = 200
        resp_gz.headers = {"Content-Encoding": "gzip"}
        resp_gz.read.return_value = b""
        with (
            patch(
                "tensor_xray.config._fetch_with_retry",
                return_value=(200, {"Content-Encoding": "gzip"}, resp_gz),
            ),
            self.assertRaises(ValueError) as ctx,
        ):
            load_adapter_config(
                "https://example.org/adapter_config.json?X-Amz-Signature=TOPSECRET123"
            )
        self.assertNotIn("TOPSECRET123", str(ctx.exception))

        # Redirect Location with CRLF must raise ValueError explicitly.
        resp_redir = Mock()
        resp_redir.status = 302
        resp_redir.getheader.return_value = "https://evil.org/a\r\nX-Inject: 1"
        resp_redir.read.return_value = b""
        resp_redir.will_close = False
        conn = Mock()
        conn.getresponse.return_value = resp_redir
        with (
            patch(
                "tensor_xray.header._get_pool",
                return_value={("https", "example.org", 443): conn},
            ),
            self.assertRaisesRegex(ValueError, "control characters"),
        ):
            _pooled_request("https://example.org/a", {})

        # Invalid bias values in adapter_config.json must be rejected.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adapter_config.json"
            p.write_text(
                json.dumps({"r": 2, "lora_alpha": 4, "bias": "ALL"}), encoding="utf8"
            )
            with self.assertRaisesRegex(ValueError, "field 'bias'"):
                load_adapter_config(p)
