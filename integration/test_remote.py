"""Opt-in HTTP check. Never fetch a full shard."""

import unittest

from tensor_xray import Header, Tensor, check_lora, inspect

REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
INDEX = (
    f"https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/{REVISION}/"
    "model.safetensors.index.json"
)
MODULE = "model.layers.0.self_attn.q_proj"


def adapter(width, dtype="BF16"):
    prefix = f"base_model.model.{MODULE}"
    tensors = {
        f"{prefix}.lora_A.weight": Tensor((2, width), dtype),
        f"{prefix}.lora_B.weight": Tensor((3584, 2), dtype),
    }
    return Header(tensors, 0, 0)


class RemoteCheckpoint(unittest.TestCase):
    def test_pinned_shards(self):
        base = inspect(INDEX)
        print(
            f"{REVISION}: {len(base.tensors)} tensors, "
            f"{base.bytes_read} of {base.file_bytes} bytes read"
        )
        self.assertEqual(len(base.tensors), 339)
        self.assertEqual(base.tensors[MODULE + ".weight"].shape, (3584, 3584))
        self.assertLess(base.bytes_read, 1024 * 1024)
        self.assertEqual(base.file_bytes - base.bytes_read, 15_231_233_024)
        self.assertEqual(check_lora(base, adapter(3584, "BF16")), [])
        mixed = check_lora(base, adapter(3584, "F32"))
        self.assertEqual(
            [(i.code, i.severity) for i in mixed], [("mixed_dtype", "warning")]
        )
        issues = check_lora(base, adapter(3585, "BF16"))
        self.assertEqual(
            [(i.code, i.tensor) for i in issues], [("shape", MODULE + ".weight")]
        )
