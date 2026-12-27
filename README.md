# Tensor X-Ray

**Catch incompatible LoRA adapters, silent merge bugs, and broken PyTorch reloads — before you download gigabytes or waste a training run.**

[![CPU tests](https://github.com/akul9rev/tensor-xray/actions/workflows/tests.yml/badge.svg)](https://github.com/akul9rev/tensor-xray/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://github.com/akul9rev/tensor-xray/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/akul9rev/tensor-xray/blob/main/LICENSE)
[![Status: Alpha](https://img.shields.io/badge/status-0.1.0a7-orange.svg)](https://github.com/akul9rev/tensor-xray/blob/main/CHANGELOG.md)

Tensor X-Ray connects **zero-dependency Safetensors header inspection** with **config-aware LoRA preflight**, **dtype-aware sharded merge verification**, and **live PyTorch reload/optimizer auditing** — all behind one scriptable CLI (`txray`) and typed Python API.

![Tensor X-Ray CLI demo showing remote Qwen2.5-7B-Instruct header inspection, LoRA preflight, and skipped vs. valid merge verification](https://raw.githubusercontent.com/akul9rev/tensor-xray/main/assets/demo.gif)

```text
Local / URL / hf:org/repo@rev
   ──► txray inspect   (stdlib HTTP range requests + keep-alive)
   ──► txray lora      (+ adapter_config.json checks)
   ──► txray merge     (sharded, ULP / rounding-aware)
   ──► verify_load()   (tied weights + optimizer refs)
```

---

## Why Tensor X-Ray?

| Failure Mode | What PyTorch / PEFT Normally Does | What Tensor X-Ray Catches |
| --- | --- | --- |
| **Wrong adapter / shape mismatch** | Discovered after downloading multi-GB weights | Bounded HTTP range check reads headers only (`<1 MiB` vs `15+ GB`) |
| **Silent `target_modules` skip** | PEFT skips unmatched names without raising | `missing_target_module` warning from `adapter_config.json` |
| **Wrong rsLoRA / pattern scaling** | User passes `alpha / r` instead of `alpha / √r` | Auto-reads `use_rslora`, `rank_pattern`, `alpha_pattern` and flags mismatches |
| **Silently skipped / broken merge** | `merge_and_unload()` can drop updates (e.g., `weight_norm`) | Reports `max_abs_diff`, `max_rel_diff`, `max_ulp`, `mismatched_pct`, and `update_ratio` |
| **BF16 / FP16 merge false positives** | Naive `allclose(rtol=1e-5)` fails on valid low-precision merges | Higham summand rounding bound separates real rounding (`warning`) from real bugs (`error`) |
| **Leftover unmerged LoRA tensors** | Extra `lora_A`/`lora_B` keys pollute merged output | Explicitly flags leftover unmerged adapter keys |
| **Conflicting tied weights** | `load_state_dict(..., strict=True)` reports zero missing keys | Detects overwritten values, untied `Parameter` objects, and storage aliasing |
| **Stale optimizer references** | `load_state_dict(..., assign=True)` disconnects optimizer silently | Detects `stale_optimizer`, `orphaned_optimizer_state`, and `duplicate_optimizer_param` |

---

## Install

```sh
# Metadata, diff, HF range inspection, and LoRA preflight (zero required dependencies)
pip install tensor-xray

# Rich terminal tables
pip install "tensor-xray[cli]"

# Local numerical merge verification and live PyTorch audits
pip install "tensor-xray[cli,verify]"
```

---

## 30-Second Quickstart

### 1. Inspect a remote Hugging Face model without downloading weights (works right after `pip install`)

```sh
# Accepts hf:org/repo, hf:org/repo@revision, direct URLs, local files, or directories
txray inspect hf:Qwen/Qwen2.5-7B-Instruct --summary
txray --json inspect hf:google-bert/bert-base-uncased
```

Real output (live run, 1.85s pinned check):

```text
Tensor X-Ray 0.1.0a4  /  ok
339 tensors across 4 shards | 7.62B params | 66,616 of 15,231,299,640 bytes
read (99.99% avoided)
┌───────┬─────────┬────────┬───────────┐
│ Dtype │ Tensors │ Params │ Size      │
├───────┼─────────┼────────┼───────────┤
│ BF16  │ 339     │ 7.62B  │ 14.19 GiB │
└───────┴─────────┴────────┴───────────┘
Est. memory: BF16/FP16 ~14.19 GiB | INT8 ~7.80 GiB | INT4 ~4.26 GiB | FP32
AdamW train ~113.48 GiB
```

For private or gated Hugging Face repos, set `HF_TOKEN` (sent **only** over HTTPS to `huggingface.co` / `hf.co` hosts; stripped on redirects, and HTTPS→HTTP redirects are refused when authenticated).

Remote sharded checkpoints fetch shard headers concurrently using thread-local HTTP keep-alive connections (`--workers 4` by default). On large models, `inspect` automatically prints a dtype breakdown, total parameter count, transfer savings percentage, and rough GiB memory estimates, capping the per-tensor table unless you pass `--all` or `--filter`.

### 2. Try the offline demo (from a source checkout)

The synthetic demo lives in the source repository (not inside the wheel). Clone the repo or unpack the sdist, install `.[cli,verify]`, and run:

```sh
python -m examples.demo demo-files
txray inspect demo-files/base.safetensors --summary
txray lora demo-files/base.safetensors demo-files/adapter.safetensors
txray merge demo-files/base.safetensors demo-files/adapter.safetensors demo-files/merged.safetensors --scale 1
```

Now swap `merged.safetensors` for `skipped.safetensors` — the headers are identical, yet `txray merge` exits `1` and flags `proj.weight` with `update_ratio=0.0 (merge appears skipped)`.

### 3. Check LoRA compatibility (with `adapter_config.json`)

```sh
txray lora hf:Qwen/Qwen2.5-7B-Instruct ./my-adapter-dir
txray lora base.safetensors adapter_model.safetensors --adapter-config adapter_config.json --json
```

When `adapter_config.json` sits beside the adapter (local or remote), Tensor X-Ray automatically checks:
- `missing_target_module` (possible silent PEFT skip)
- `rank_mismatch` (declared `r` vs. tensor rank)
- `mixed_dtype` warnings (e.g., `F32` adapter vs. `BF16` base)
- `fan_in_fan_out` transposed `Conv1D` weights (e.g., GPT-2)
- Explicit refusal/hints for DoRA (`lora_magnitude_vector`), quantized bases (`qweight`, `quant_state`, `weight_scale_inv`), Diffusers/Kohya `lora_down`/`lora_up`, named adapter keys (`.default.`), and `model.` prefix mismatches.

### 4. Verify a single-file or sharded LoRA merge

```sh
# Scale is read automatically from sibling adapter_config.json (handles rsLoRA & patterns)
txray merge ./base-dir ./adapter-dir ./merged-dir

# Or override scale and tolerances explicitly
txray merge base.safetensors adapter.safetensors merged.safetensors --scale 2 --rtol 1e-3 --atol 1e-3
```

---

## Audit a Live PyTorch Model and Optimizer

Pass an **independent** tensor snapshot (never `model.state_dict()`, which can share live storage).

```python
from safetensors.torch import load_file
from tensor_xray import verify_load

expected = load_file("checkpoint.safetensors", device="cpu")
findings = verify_load(
    model,
    expected,
    optimizer=optimizer,
    tied=[("embed.weight", "head.weight")],
)
for issue in findings:
    print(issue.severity, issue.code, issue.tensor, issue.detail)
```

Catches:
- Missing/extra keys (`key`), shape/dtype mismatches (`layout`), unmaterialized tensors (`meta`), `NaN`/`Inf` (`nonfinite`), and value mismatches (`values`) with diff metrics.
- Broken `Parameter` identity (`untied`, noting when distinct `Parameter` objects share storage).
- Stale `optimizer.param_groups` references (`stale_optimizer`), duplicate entries (`duplicate_optimizer_param`), and orphaned `optimizer.state` buffers (`orphaned_optimizer_state`).

---

## CLI Reference

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `txray inspect TARGET` | Header, dtype breakdown, params, savings %, est. memory | `--summary`, `--all`, `--filter PAT`, `--limit N`, `--workers N` |
| `txray diff BEFORE AFTER` | Structural diff (names, shapes, dtypes) + bytes avoided | `--workers N` |
| `txray lora BASE ADAPTER` | Linear LoRA + `adapter_config.json` preflight | `--adapter-config PATH_OR_URL`, `--strict`, `--workers N` |
| `txray merge BASE ADAPTER MERGED` | Local single-file or sharded numerical merge check | `--scale F`, `--rtol F`, `--atol F`, `--adapter-config PATH`, `--strict` |

Global flags: `--json` (accepted before **or** after any subcommand) and `--version`.

**Exit codes:** `0` = ok (or warnings only, unless `--strict`), `1` = errors, structural differences, or warnings under `--strict`, `2` = invalid input or I/O error.

Note: `--strict` promotes warnings to exit code `1`; it does not enable exact zero-tolerance numerical comparisons. For exact elementwise checks in CI, pass:

```sh
txray merge BASE ADAPTER MERGED --strict --rtol 0 --atol 0
```

---

## CI/CD Gate Example (GitHub Actions)

```yaml
- name: Verify LoRA merge
  run: |
    pip install "tensor-xray[verify]"
    txray --json merge ./base ./adapter ./merged > merge-report.json
```

---

## How Tensor X-Ray Compares

| Capability | `huggingface_hub` | `sft-cli` | `lora-mergecheck` | **Tensor X-Ray** |
| --- | :---: | :---: | :---: | :---: |
| Zero-dependency remote HTTP range inspection | No (needs hub stack) | Local focus | No | **Yes** |
| `adapter_config.json` (rsLoRA / patterns / skipped targets) | No | No | Partial | **Yes** |
| Sharded numerical merge verification | No | No | Yes | **Yes** |
| Higham summand rounding check (BF16/FP16) | No | No | ULP-based | **Yes** |
| Live PyTorch `verify_load` + `optimizer.state` audit | No | No | No | **Yes** |
| Interactive TUI / tensor editing / SVD resize | No | **Yes** | No | No (deliberate) |

---

## Benchmarks (Reproducible Locally)

Run `python -B -m examples.benchmark` (1,024 tensors, ~16 MiB synthetic payload, 31 warm local reads, Windows / Python 3.13):

| Layout | Metadata Read | Total File Bytes | Median | p95 |
| --- | ---: | ---: | ---: | ---: |
| Single file | 95,848 B | 16,873,064 B | 3.16 ms | 4.28 ms |
| 4-shard index | 137,562 B | 16,914,778 B | 7.60 ms | 9.23 ms |

Remote snapshot recorded in `CONTEXT.md` (25 Dec 2026): `google-bert/bert-base-uncased` read **24,056 bytes** to inspect **206 tensors** in a **440,449,768-byte** file (>99.99% payload avoided). Measurements cover response bodies only — exclude TCP/TLS/redirect overhead.

---

## Boundaries & Honest Non-Claims

- Supports Safetensors and `.safetensors.index.json` only (no GGUF, ONNX, pickle, or PyTorch DCP).
- Does **not** execute model code or deserialize pickles during inspection.
- Structural `lora` / `diff` passes **cannot** prove training quality, identical base weights across same-shaped checkpoints (e.g., Base vs. Instruct), or non-zero trained updates.
- Merge checks verify linear PEFT `lora_A`/`lora_B` weights in dense floating-point (`F16`/`BF16`/`F32`/`F64`) and directly verify mapped `modules_to_save` (flat or nested sequential) and trained `bias="all"` tensors against their saved adapter values. Tested against **PEFT 0.15.2** (including `use_rslora`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`, `target_modules`, `exclude_modules`, `layers_to_transform`, and `layers_pattern`). `verify_load()` checks dense strided tensors (including FP8 and complex magnitude diagnostics) and reports structured warnings (`uninitialized`, `unsupported_state`, `unsupported_layout`, `unsupported_quantized`) for lazy, non-tensor extra state, sparse, nested, and quantized buffers instead of crashing. DoRA magnitude vectors, Diffusers `lora_down`/`lora_up`, and quantized merge math are surfaced explicitly rather than guessed.
- Pattern lookup (`alpha_pattern`, `rank_pattern`) follows PEFT 0.15.2 `get_pattern_key()` first-match insertion order (not exact-match priority). Overlapping keys with conflicting values emit an `ambiguous_pattern` warning (and fail under `--strict` unless disambiguated with `--scale`), because PEFT `save_pretrained()` can reorder dictionary keys during serialization.
- Memory estimates are rough parameter-count lower bounds (exclude KV cache, activations, and runtime allocator overhead). Metadata header inspection uses minimal memory, while numerical `verify_merge()` allocates temporary `float32`/`float64` diagnostic buffers proportional to each checked layer.
- Default merge tolerances are approximate and dtype-aware (catching common missing, reversed, doubled, scaled, and localized errors while permitting minor low-precision rounding; differences around `1 * eps` can be indistinguishable from native rounding). Pass `--rtol 0 --atol 0` for exact elementwise verification (note that exact mode may reject legitimate alternative accumulation orders).
- Pre-release alpha (`0.1.0a7`). Only inspect trusted URLs.

---

## Contributing & Documentation

- [CHANGELOG.md](https://github.com/akul9rev/tensor-xray/blob/main/CHANGELOG.md) · [CONTRIBUTING.md](https://github.com/akul9rev/tensor-xray/blob/main/CONTRIBUTING.md) · [SECURITY.md](https://github.com/akul9rev/tensor-xray/blob/main/SECURITY.md) · [CONTEXT.md](https://github.com/akul9rev/tensor-xray/blob/main/CONTEXT.md)
- License: [MIT](https://github.com/akul9rev/tensor-xray/blob/main/LICENSE)
