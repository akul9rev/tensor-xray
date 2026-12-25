import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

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
