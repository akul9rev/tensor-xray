import io
import json
import struct
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from tensor_xray import Header, Tensor, check_lora, diff, inspect
from tensor_xray.__main__ import main


def pack(raw):
    return struct.pack("<Q", len(raw)) + raw


def fixture():
    return pack(
        b'{"w":{"dtype":"F32","shape":[1024,1024],"data_offsets":[0,4194304]}}'
    ) + bytes(4194304)


class Reader(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "data"

    def test_malformed(self):
        for raw in [
            b"x",
            struct.pack("<Q", 2**40),
            pack(b'{"a":{},"a":{}}'),
            pack(b'{"__metadata__":0}'),
            pack(b'{"a":{"shape":[true],"dtype":"U8","data_offsets":[0,1]}}') + b"x",
            pack(b'{"a":{"shape":[],"dtype":"F32","data_offsets":[1,5]}}') + bytes(5),
            pack(b'{"a":{"shape":[2],"dtype":"U8","data_offsets":[0,1]}}') + b"x",
            pack(b"{}") + b"x",
            fixture()[:-1],
        ]:
            with self.subTest(prefix=raw[:40]), self.assertRaises(ValueError):
                self.file.write_bytes(raw)
                inspect(self.file)

    def test_empty_scalar(self):
        self.file.write_bytes(
            pack(
                b'{"a":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"b":{"dtype":"I8","shape":[0],"data_offsets":[0,0]}}'
            )
            + bytes(4)
        )
        info = inspect(self.file)
        self.assertEqual(info.tensors["b"].size, 0)
        self.assertEqual(info.tensors["a"].size, 4)

    def test_http(self):
        data = fixture()
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                start, end = map(int, self.headers["Range"][6:].split("-"))
                calls.append((start, end))
                self.send_response(200 if self.path == "/ignore" else 206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header(
                    "ETag", '"v2"' if start and self.path == "/change" else '"v1"'
                )
                self.end_headers()
                self.wfile.write(data[start : end + 1])

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                result = inspect(url)
                self.file.write_bytes(data)
                self.assertEqual(result, inspect(self.file))
                self.assertEqual(calls, [(0, 7), (8, len(data) - 4194304 - 1)])
                for case in ("/ignore", "/change"):
                    with self.assertRaises(ValueError):
                        inspect(url + case)
            finally:
                server.shutdown()
                thread.join()

    def test_cli(self):
        self.file.write_bytes(fixture())
        for cmd, code in [
            (["inspect", str(self.file)], 0),
            (["lora", str(self.file), str(self.file)], 1),
            (["inspect", str(self.file) + ".missing"], 2),
        ]:
            with (
                patch("sys.argv", ["txray", *cmd, "--json"]),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(main(), code)
                self.assertIn("status", json.loads(out.getvalue()))


def hdr(**entries):
    return Header({k: Tensor(v, "F32") for k, v in entries.items()}, 0, 0)


class Structure(unittest.TestCase):
    def test_diff(self):
        self.assertEqual(
            [i.code for i in diff(hdr(a=(1,), b=()), hdr(a=(), c=(2,)))],
            ["changed", "removed", "added"],
        )

    def test_adapter(self):
        a = "base_model.model.proj.lora_A.weight"
        b = "base_model.model.proj.lora_B.weight"
        adapter = hdr(**{a: (2, 3), b: (4, 2)})
        base = hdr(**{"proj.weight": (4, 3)})
        self.assertFalse(check_lora(base, adapter))
        for model, update, code in [
            (base, hdr(**{a: (2, 3)}), "incomplete"),
            (base, hdr(**{a: (2, 3), b: (4, 1)}), "shape"),
            (hdr(), adapter, "target"),
            (
                hdr(**{"proj.weight": (4, 3), "base_model.model.proj.weight": (4, 3)}),
                adapter,
                "target",
            ),
            (base, hdr(), "no_pairs"),
        ]:
            self.assertEqual(check_lora(model, update)[0].code, code)
