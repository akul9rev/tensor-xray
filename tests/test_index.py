"""Small, dependency-free indexed Safetensors fixtures."""

import io
import json
import math
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tensor_xray import check_lora, diff, inspect, verify_merge
from tensor_xray.__main__ import main


def binary(weights):
    header, end = {}, 0
    for key, shape in weights.items():
        start = end
        end += math.prod(shape) * 4
        header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [start, end]}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + bytes(end)


class Index(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / "model.safetensors.index.json"
        self.first = self.root / "part-01.safetensors"
        self.second = self.root / "part-02.safetensors"
        self.left = {"proj.weight": [4, 3], "proj.bias": [4]}
        self.right = {"head.weight": [2, 4]}
        self.first.write_bytes(binary(self.left))
        self.second.write_bytes(binary(self.right))
        self.mapping = {
            **dict.fromkeys(self.left, self.first.name),
            **dict.fromkeys(self.right, self.second.name),
        }
        self.write(self.mapping)

    def write(self, mapping):
        self.index.write_text(json.dumps({"weight_map": mapping}), encoding="utf8")

    def test_equivalence_and_bytes(self):
        ref = self.root / "one.safetensors"
        ref.write_bytes(binary(self.left | self.right))
        model = inspect(self.index)
        self.assertEqual(diff(inspect(ref), model), [])
        self.assertEqual(
            model.file_bytes,
            sum(p.stat().st_size for p in (self.index, self.first, self.second)),
        )
        self.assertEqual(model.file_bytes - model.bytes_read, 96)

    def test_cli_and_adapter(self):
        adapter = self.root / "adapter.safetensors"
        adapter.write_bytes(
            binary({"proj.lora_A.weight": [1, 3], "proj.lora_B.weight": [4, 1]})
        )
        self.assertEqual(check_lora(inspect(self.index), inspect(adapter)), [])
        for cmd, args, code in [
            ("inspect", [], 0),
            ("lora", [str(adapter)], 0),
            ("diff", [str(self.first)], 1),
        ]:
            with (
                patch("sys.argv", ["txray", cmd, str(self.index), *args, "--json"]),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(main(), code)
                self.assertIn("status", json.loads(out.getvalue()))
        self.second.unlink()
        with (
            patch("sys.argv", ["txray", "inspect", str(self.index), "--json"]),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(main(), 2)
            self.assertIn(self.second.name, json.loads(out.getvalue())["error"])

    def test_missing_or_duplicate(self):
        for weights, reason in [
            ({}, "missing"),
            (self.right | self.left, "duplicate"),
            (self.right | {"extra": [1]}, "unindexed"),
        ]:
            self.second.write_bytes(binary(weights))
            with self.assertRaisesRegex(ValueError, reason):
                inspect(self.index)

    def test_invalid_index(self):
        for raw in [
            "[]",
            "{}",
            '{"weight_map":{}}',
            '{"weight_map":{"w":"a.safetensors","w":"b.safetensors"}}',
        ]:
            self.index.write_text(raw, encoding="utf8")
            with self.assertRaises(ValueError):
                inspect(self.index)
        self.write(self.mapping)
        with (
            patch("tensor_xray.index.MAX_SHARDS", 1),
            self.assertRaisesRegex(ValueError, "exceeds"),
        ):
            inspect(self.index)
        with (
            patch("tensor_xray.index.LIMIT", 8),
            self.assertRaisesRegex(ValueError, "exceeds"),
        ):
            inspect(self.index)

    def test_paths_checked_before_any_shard(self):
        for path in [
            "../a.safetensors",
            r"..\a.safetensors",
            "/a.safetensors",
            "https://host/a.safetensors",
            "%2Fa.safetensors",
            "C:a.safetensors",
            "nul.safetensors",
            "a.bin",
            None,
        ]:
            self.write(self.mapping | {"bad": path})
            with (
                patch("tensor_xray.index._inspect_file") as reader,
                self.assertRaisesRegex(ValueError, "Unsafe"),
            ):
                inspect(self.index)
            reader.assert_not_called()

    def test_resolved_path_escape(self):
        original = Path.resolve
        resolved_root = original(self.root, strict=True)
        target = resolved_root / self.first.name

        def resolve(path, **kwargs):
            if path == target:
                return resolved_root.parent / self.first.name
            return original(path, **kwargs)

        with (
            patch.object(Path, "resolve", resolve),
            self.assertRaisesRegex(ValueError, "Unsafe"),
        ):
            inspect(self.index)

    def test_remote_ranges(self):
        url = "https://example.org/repo/rev/"
        requests = []

        def serve(request, timeout):
            name = request.full_url.removeprefix(url)
            self.assertIn(name, [self.index.name, self.first.name, self.second.name])
            data = (self.root / name).read_bytes()
            interval = request.get_header("Range")
            requests.append((name, interval))
            if interval:
                start, end = map(int, interval[6:].split("-"))
                response = io.BytesIO(data[start : end + 1])
                response.status = 206
                response.headers = {
                    "Content-Range": f"bytes {start}-{end}/{len(data)}",
                    "ETag": '"fixed"',
                }
                if start:
                    self.assertEqual(request.get_header("If-match"), '"fixed"')
            else:
                response = io.BytesIO(data)
                response.status = 200
                response.headers = {}
            return response

        with (
            patch("tensor_xray.index.urlopen", serve),
            patch("tensor_xray.header.urlopen", serve),
        ):
            self.assertEqual(inspect(url + self.index.name), inspect(self.index))
        expected = [(self.index.name, None)]
        for file in (self.first, self.second):
            length = struct.unpack("<Q", file.read_bytes()[:8])[0]
            expected.extend(
                [(file.name, "bytes=0-7"), (file.name, f"bytes=8-{length + 7}")]
            )
        self.assertEqual(requests[0], expected[0])
        self.assertCountEqual(requests, expected)
        for file in (self.first, self.second):
            file_reqs = [interval for name, interval in requests if name == file.name]
            length = struct.unpack("<Q", file.read_bytes()[:8])[0]
            self.assertEqual(file_reqs, ["bytes=0-7", f"bytes=8-{length + 7}"])

    def test_no_remote_numerical_merge(self):
        with self.assertRaisesRegex(ValueError, "local"):
            verify_merge(
                "https://example.org/model.safetensors.index.json",
                self.first,
                self.second,
                scale=1,
            )
        with self.assertRaisesRegex(ValueError, "local"):
            verify_merge("hf:org/repo", self.first, self.second, scale=1)
