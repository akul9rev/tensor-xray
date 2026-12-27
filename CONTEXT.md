# Tensor X-Ray • Engineering context

Started 25 December 2026 | Maintained alongside the source | Read README.md for usage

## Problem

An ML engineer wants to try a LoRA adapter with a large model. A mismatched projection may surface only after gigabytes have been transferred. Even matching names can hide a second problem. Two entries can refer to one live weight, and loading one can overwrite the other. After a reload the optimizer can even hold obsolete parameters. A successful load alone gives little evidence about the next training step.

## Solution and goal

Connect two checks through a shared tensor description. Read only the Safetensors header to check structural compatibility before downloading model weights. Then compare expected values with a live PyTorch model and check that optimizer references still belong to it. Keep the library usable on a CPU. Make each failure local to a named tensor and distinguish incomplete evidence from a pass.

## Intended impact and evidence

- Reduce unnecessary transfers. Report bytes read alongside full file size. Measure response bodies separately from network overhead.
- Catch incorrect loads before training. Pair each failure fixture with a correct control and record false positives.
- Help contributors reproduce failures. Keep the example offline, the interface scriptable and tests deterministic.
- Measure adoption only after a release. No user counts, speed or memory targets are results.

## Scope and decisions

Current scope (0.1.0a3) extends item 1 to indexed Safetensors for metadata operations. Numerical verification still uses individual files. See entries 09 and 10.

1. Start with one Safetensors file per source and standard linear LoRA A/B pairs. A single well-tested path gives clearer evidence than partial support across unrelated formats.
2. Keep inspection independent of PyTorch. Use an optional local verification layer for numerical claims. A header cannot establish the contents of a weight, prove the base revision or guarantee a successful merge.
3. Keep CLI output readable in terminals and parseable in CI. No model execution or pickle deserialization during inspection.
4. Keep the repository local during development. The proposed distribution name is unreserved. Decide ownership and public release with the maintainer.
5. Comparable tools include sft-cli, lora-preflight and lora-mergecheck. Our focus is following the same tensor from file metadata to in-memory checks. No claim of exclusive functionality.

## Engineering log

### 2026-12-25 • 01 • Intake

- Checked the workspace before writing. Created a new project directory alongside existing work. No parent repository or existing project files were changed.
- Found Python 3.13.2, setuptools 80.9 and torch 2.8.0. Rich and safetensors were absent from the default environment.
- Wrote this document first. Keep the user guide separate and record design changes, test commands, failures, fixes and remaining risks here with each contribution.

### 02 • Isolate the environment and define interfaces

- Initialized a local main branch and used python -m venv --system-site-packages .venv to reuse CPU torch. Installed Rich 15.0.0, safetensors 0.8.0 and Ruff 0.17.8 into the environment only.
- Added pyproject.toml with an alpha version, a txray entry point and optional cli, verify and dev extras. Ignored model files, environment files and build outputs.
- Chose Python 3.10+ and dataclasses for Header, Tensor and Finding. A finding stores a code, tensor name and explanation so JSON and terminal output agree.

### 03 • Bound inspection work in tensor_xray/header.py

- Read the 8-byte little-endian length, cap header input at 16 MiB and fetch exactly the declared JSON. Local file size comes from seek. Remote size comes from Content-Range.
- Require 206, identity encoding, exact ranges, consistent totals and ETags. Use If-Match with strong tags. A URL without an ETag can change undetected at the same size. Prefer immutable URLs.
- Reject duplicate keys, invalid metadata, ambiguous shapes, unknown dtype widths, inconsistent spans, gaps, overlaps and trailing data. Empty tensors can legitimately occupy zero bytes. The cap bounds input size, not Python process memory.
- Reference https://huggingface.co/docs/safetensors/main/en/metadata_parsing

### 04 • Build structural and numerical checks

- checks.py compares names, dtypes and shapes. Match each LoRA module exactly or after removing one PEFT base_model.model. prefix. Reject ambiguous targets. Require floating W[out,in], A[r,in], B[out,r] with positive dimensions.
- runtime.py accepts an independent snapshot. Compare keys, shapes, dtypes, finiteness and values. Optional tied pairs check Parameter identity. Optional optimizer checking uses object identity so frozen and intentionally omitted parameters are allowed.
- Local merge verification reuses the same target mapping, checks the output layout first, then compares each W + scale * (B @ A). Untouched tensors must remain exactly equal. Default scale is never guessed. One whole layer can still take significant RAM.
- No trained-state inference from zeros or distributions. A zero tensor can be intentional. No claim to detect reordering of optimizer state on the same live objects.

### 05 • First end-to-end run

- Added inspect, diff, lora and merge subcommands plus JSON and optional Rich rendering. Added examples/demo.py using synthetic 3-by-3 CPU weights in a fresh directory.
- Ran python -m examples.demo. Compatible shapes and a correct merge returned empty findings. A skipped update produced a values finding for proj.weight.
- Tied an embedding and output head to one Parameter, then loaded inconsistent values under strict=True. PyTorch reported all keys matched. The verifier identified embed.weight as overwritten.
- Ran python -m tensor_xray inspect demo-files/base.safetensors. The table printed one F32 tensor and 80 of 116 file bytes read. This tiny fixture is a functional test only.

### 06 • Regression suite and fixes

- tests/test_header.py covers scalar and empty tensors, bad lengths and spans, duplicate keys, structural changes, PEFT prefixes, incomplete and ambiguous targets and CLI JSON exit codes. The local HTTP server asserts both requested ranges against a 4 MiB payload and simulates ignored requests and changed ETags.
- tests/test_runtime.py exercises a tied-value conflict, broken identity, stale SGD objects after assign=True, valid zero values, infinities, NaN, correct and skipped merges and changes to an untouched bias.
- Ran python -m unittest discover -s tests -v. All ten test methods passed. Initial Ruff run flagged nine issues. Applied eight import and style corrections and retained ValueError for invalid file contents with a documented local exception to TRY004.
- Hardened integer and exact comparisons with torch.equal, explicitly refused remote merge paths and translated safetensors parser exceptions into file errors. Reran the ten tests successfully on Python 3.13.2 with PyTorch 2.8.0+cpu on Windows. Ruff check and format checks passed.

### 07 • Live HTTP smoke test

- First tried hf-internal-testing/tiny-random-BertModel/resolve/main/model.safetensors. Received HTTP 404. Switched to repos exposing the requested file. There was no fallback to a full download.
- Reproduce with python -m tensor_xray inspect https://huggingface.co/REPO/resolve/main/model.safetensors --json and replace REPO with each entry below. The original run used inspect(url) and printed file_bytes, bytes_read and len(tensors).

| Public repo | File bytes | Header plus prefix | Tensors |
| --- | ---: | ---: | ---: |
| hf-internal-testing/tiny-random-bert | 520212 | 10760 | 100 |
| google-bert/bert-base-uncased | 440449768 | 24056 | 206 |

These are snapshots on mutable branches. Measurements cover successful response bodies only. Repeat on pinned revisions before making performance claims.

### 08 • Package and collaboration

- Added a separate README, a contributor workflow and a draft MIT license for maintainer review. Added planned Ubuntu CPU CI for Python 3.10 and 3.13. Hosted jobs have not run.
- Built with python -m pip wheel --no-deps --no-build-isolation . -w dist and installed the resulting 0.1.0a1 wheel into the project virtual environment. Confirmed the import resolved to site-packages from the parent folder and the installed txray inspect and txray merge returned JSON status ok. Verified python -S -m tensor_xray inspect demo-files/base.safetensors --json from source without installed dependencies.
- Release state is local only. The source archive uses tracked files. Exclude the virtual environment, downloaded assets, demo outputs, local Git identity and secrets. This is an AI-assisted initial implementation awaiting independent contributor review. No GitHub push, PyPI upload or name reservation.

## Handoff • suggested independent tasks

| Work area | Starting point | Acceptance test |
| --- | --- | --- |
| Shard follow-up | Exercise a pinned public checkpoint over HTTP | Confirm range behavior, byte counts and one negative case against a real server. |
| Adapter coverage | Extend checks._plan using explicit config | Real small PEFT export and negative control. Preserve rejection of unsupported formats. |
| Training correctness | Extend runtime verification with a saved name manifest | Swap two equal-shaped parameters, detect momentum reassignment, and pass unchanged order. |
| Benchmarks | Add a reproducible benchmark script | Pin revisions. Report bytes, requests, median elapsed time and peak process memory separately. |
| Release | Review packaging, license and docs | Run clean Linux and Windows installs, confirm project name and choose public repo before publication. |

## Maintenance rule

Append the dated record before each handoff. Include failed experiments and corrections. Update current scope when it changes. Keep credentials, private paths, real user data and model files out of examples.

### 2026-12-26 / 09 / Continue the original alpha

- Codex, feature/sharded-inspection. Goal: inspect a split checkpoint with the existing metadata API and no torch dependency. In a1, passing a JSON index to inspect treated the JSON as an eight-byte binary length and failed.
- The original project directory was read-only here. A normal local clone failed to start Git's shell. Restored the original commit a863e2d in a separate working copy from local Git objects. Compared all 15 tracked files against the original checkout, identical after newline normalization. No model data, private configuration or environment copied.
- Keep single-file inspection as the source of truth for each shard. Verify each name against its assigned file before combining results. Keep numerical merge verification limited to single files.

### 2026-12-26 / 10 / Indexed Safetensors, 0.1.0a2

- Added tensor_xray/index.py and routed .safetensors.index.json through header.inspect. The existing Header, diff and LoRA APIs remain unchanged. Group weight_map by sibling filename, validate names before accessing shards, reject local path escapes and compare each referenced header with its assigned keys. Both byte totals include the index once. Cap the index and each header separately at 16 MiB, with up to 256 shards. Use trusted sources. A mutable remote snapshot can still change between shards.
- Updated CLI help, runtime merge guard, package version, README and examples/demo.py. Added tests/test_index.py. Before this change, index JSON produced a binary length error. The same inspect command now reports two demo tensors and reads 270 of 294 bytes including the index. These tiny fixtures test correctness only.
- Windows, Python 3.13, original CPU environment. python -m unittest discover -s tests -v ran 18 methods. 17 passed including all eight new tests. The existing test_header.Reader.test_http errored on the loopback connection with WinError 10013, also observed on a1. Kept this test enabled. The simulated remote test checked one index GET and four exact ranges with If-Match. Real HTTP and hosted CI remain unverified here.
- ruff check . and ruff format --check . passed. Ran python -m examples.demo with a fresh output path. Both adapter layouts and correct merge passed. A skipped merge and a shared-weight overwrite produced the expected values findings. The CLI diff of flat and split adapters was clean.
- Built with python -m pip wheel --no-deps --no-build-isolation --no-index . -w dist. Installed the wheel into an isolated target with --no-index --no-deps. From outside the checkout, Python -S with that target on PYTHONPATH imported the installed package and returned status ok for inspect and lora on the split fixture.
- Next: verify a pinned sharded checkpoint online, then test a real PEFT export and a deliberately mismatched control. Keep GGUF exploratory. No publication or license approval.

## 2026-12-26 / 11 / Integration checks on feature/sharded-inspection

- Added independent manual workflow jobs and integration tests. See CONTRIBUTING.md for commands. Kept the network and PEFT dependencies out of the default suite.
- Verified the published Qwen/Qwen2.5-7B-Instruct index at https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/model.safetensors.index.json via web access. Extracted all 339 assignments and exercised _group locally (82, 97, 97, 63). The published metadata reports 15,231,233,024 payload bytes. This checks the manifest only. The HTTP test pins a09a35458c702b33eeacc393d103063234e8bc28.
- Initially verify_merge imported safetensors before rejecting index inputs. Moved the import after validation and limited the test helper import to test_merge. No skipped tests. Windows Python 3.13, python -m unittest discover -s tests -v now runs 18 tests, 16 pass including the index rejection and three live PyTorch checks. test_http hits WinError 10013 and test_merge needs safetensors. CLI lora passed on the existing local split adapter.
- Remote integration stopped at DNS resolution (11001). PEFT integration could not import peft. Ruff unavailable. Next run both manual jobs and the complete CPU suite in a connected environment before claiming integration support.

## 2026-12-26 / 12 / Local alpha 0.1.0a3 on feature/sharded-inspection

- Rejected nonfinite and negative tolerances, checked invalid scales before optional imports, and handled interrupted HTTP responses in CLI JSON. Added Content-Length validation and offline HTTPResponse tests. Kept the original loopback and file-backed tests enabled.
- Separated the layer comparison in runtime.py from file access. Four floating types passed rectangular correct, skipped and altered-bias controls. Independently decoded the saved F32 demo payloads with torch.frombuffer for a local arithmetic check. Correct merge returned no findings and skipped merge returned values on proj.weight. This does not exercise safe_open.
- python -m unittest discover -s tests -v on Windows Python 3.13.2, torch 2.8.0: 23 passed out of 25. test_http blocked by WinError 10013, test_merge lacks safetensors. PyPI DNS failed with 11001. The live integrations and Ruff remain outstanding.
- python -m examples.benchmark uses 31 timed local warm reads per layout. Validate each distinct shard filename once. Before change the four-shard median was 26.282 ms in one run. After change three run medians ranged from 18.795 to 23.416 ms (flat 5.686 to 7.155 ms). This is a local observation, not a general speed guarantee.
- Added MANIFEST.in, modern license metadata and Windows/Linux build jobs. Built the sdist with setuptools.build_meta.build_sdist and ran python -m pip wheel --no-deps --no-build-isolation --no-index on the archive. Installed the resulting wheel in a new empty Windows venv outside the repository. CLI inspect, diff and lora passed on the split demo. Invalid scale returned JSON and code 2.
- Remaining release checks: full suite with dependencies, live pinned checkpoint and PEFT integration, Ruff, Linux packaging and Twine checks. The project has no Git remote. Confirm ownership, license and distribution name before any public release.

## 2026-12-26 / 13 / Release validation follow-up

- Replayed the public Qwen2.5-7B-Instruct weight map with simulated BF16 shard headers derived from config.json. The offline replay matched 339 tensors, 15,231,233,024 payload bytes and both adapter controls. No real shard data was transferred. This is distinct from a live range test.
- Added release_check.py for a connected Windows or Linux host and packaged it in the source distribution. The manual Alpha release checks workflow now includes the CPU and packaging matrix. No publishing step.
- The local run reported failed steps for the pinned checkpoint, build tools and CPU PyTorch in the temporary environment. DNS resolution failed. WSL access was denied and the Docker engine was unavailable. Unit suite remains 23/25 with the same two environment errors. No hosted job was run.

## 2026-12-26 / 14 / Windows release-check fixes

- The connected Windows run reported PEFT success and failures for lint, format, unit tests and demo. Its final summary did not include the earlier tracebacks. Reused cached wheels to reproduce the issues.
- Combined nested context managers, normalized mixed line endings and verified Ruff 0.17.8 check and format on all Python files. Safetensors 0.8.0 imports NumPy during save_file. The verification extra now installs NumPy before unit tests and demo, independently of later PEFT installation.
- Confirmed the demo failed with NumPy unavailable. With NumPy 2.5.5, both the file-backed merge test and demo passed on PyTorch 2.16.0+cpu. The demo correctly flagged skipped merges and conflicting shared weights. Local suite passed 24 of 25. The unchanged HTTP loopback test hit WinError 10013 under local network restrictions. A connected full rerun is still needed.

## 2026-12-26 / 15 / Alpha 0.1.0a4 upgrade (config-aware, sharded merge, Higham rounding, keep-alive, HF shorthand)

- Added `tensor_xray/config.py` (`AdapterConfig`, `load_adapter_config`, `discover_adapter_config`) supporting `use_rslora`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`, `target_modules` (missing-target warnings), `modules_to_save`, and `use_dora` detection.
- Fixed BF16/FP16 merge false positives by adding dtype-aware defaults and a lazy Higham summand rounding check (`rounding` warning vs hard `values` error), plus quantitative diff metrics (`max_abs_diff`, `max_rel_diff`, `max_ulp`, `mismatched_pct`, `update_ratio`).
- Extended `verify_merge` to support local sharded `.safetensors.index.json` checkpoints via LRU-bounded `_CheckpointReader`, auto-scale from `adapter_config.json`, leftover `lora_` key hints, and in-place accumulation.
- Extended `verify_load` to detect `orphaned_optimizer_state`, `duplicate_optimizer_param`, and storage-level aliasing on `untied`.
- Added thread-local HTTP keep-alive pooling, bounded concurrent remote shard reads (`--workers`), `hf:org/repo[@rev]` shorthand with host-scoped `HF_TOKEN`, local directory resolution, `User-Agent`, and transient retry/backoff.
- Fixed uppercase URL schemes, case-insensitive `Content-Encoding: identity`, `bool` rejection for `scale`/`rtol`/`atol`, and non-standard JSON constants (`NaN`/`Infinity`).
- Polished CLI (`--version`, global `--json`, `--summary`, `--all`, `--filter`, `--limit`, `--rtol`, `--atol`, `--adapter-config`, targeted control-char escaping, summary dtype/memory stats, transfer stats on `diff`/`lora`), added `py.typed`, updated `pyproject.toml`, `README.md`, `CHANGELOG.md`, `SECURITY.md`, GitHub Actions (`tests.yml` with Windows unit tests + `mypy`, `release.yml`), and issue/PR templates.
- Verified on Windows Python 3.13: `ruff format --check .` (24 files), `ruff check .`, all 36/36 unit tests (including `test_merge` and sharded `verify_merge` with rsLoRA auto-scale & leftover `lora_` detection), `integration.test_peft` (F32 + BF16 + `use_rslora=True`), `integration.test_remote` with `-W error::ResourceWarning` (live pinned `Qwen/Qwen2.5-7B-Instruct`, 66,616 of 15,231,299,640 bytes read), `examples.demo` + Rich CLI (`hf:` shorthand, `--summary`, good & skipped merge exit codes), `build --no-isolation`, `twine check --strict`, and clean empty-venv wheel install (`py.typed` included, `pip check` clean).
- Remaining manual steps requiring maintainer account/repo: run `mypy tensor_xray` (not cached offline here), push to GitHub, confirm green GitHub Actions across Ubuntu/Windows, confirm `LICENSE` copyright holder, verify `tensor-xray` is unreserved on PyPI, and publish via TestPyPI / Trusted Publishing.

## 2026-12-26 / 16 / Tester review fixes (small skipped merge, corrupt config, JSON arg errors)

- Caught completely unchanged target weights in `runtime._compare` whenever `expected != base_weight` in `w.dtype`, before applying `allclose` or rounding tolerances (fixes false-negative pass on small representable skipped BF16/FP16 merges). Zero-update adapters (`expected == base_weight`) still pass cleanly.
- Changed `config.discover_adapter_config` to distinguish absent configs (`None` on missing local file or HTTP 404/410) from present/invalid configs (propagate JSON/schema errors and non-404 HTTP errors in `lora` and `merge`, even when `--scale` is explicit).
- Added `_TxrayParser` so `argparse` errors (unknown flags, missing args, invalid numeric types) emit valid JSON `{"status": "error", "error": ...}` with exit code 2 whenever `--json` is passed before `--`.
- Added regression tests covering all three findings (`tests/test_validation.py`, `tests/test_config_and_lora.py`).

## 2026-12-26 / 17 / Final tester edge cases (borderline rounding loss, strict config types)

- Distinguished genuine skipped merges from borderline sub-/single-ULP native BF16/FP16 rounding loss (`_is_vanished_to_rounding`): when `actual == base` and `expected != base` under auto tolerances, updates within `~1 ULP` emit a `rounding` warning (`severity="warning"`) instead of a hard `values` error. Larger skipped updates (e.g., `2 * eps` on `1.0`, or `5e-4` on `0.0`) and explicit strict tolerances (`rtol=0, atol=0`) still hard-fail.
- Added strict type validation for all `adapter_config.json` fields (`_opt_bool`, `_opt_str`, `_opt_pos_int`, `_opt_pos_float`, `target_modules`, `modules_to_save`, `rank_pattern`, `alpha_pattern`), rejecting values like `"use_rslora": "false"`. Unknown extra keys remain ignored for forward compatibility.
- Added regression tests covering both edge cases.

## 2026-12-27 / 18 / Final pre-release audit fixes (delta check, HTTPS auth, 2D guard, HTTP statuses, CLI filters, release gates)

- Checked LoRA update direction (`update_cosine`) and magnitude (`update_ratio`) directly against `expected - base` in `runtime._compare`, catching reversed, doubled, and half-applied small BF16/FP16 updates even when they sit within full-weight `rtol`. Added `--strict` on `lora` and `merge` to exit 1 on warnings.
- Restricted `HF_TOKEN` `Authorization` headers strictly to HTTPS `huggingface.co`/`hf.co` URLs and refused authenticated HTTPS-to-HTTP redirects in `header.py`.
- Checked 2D non-empty matrix dimensionality before indexing `a.shape`/`b.shape` in `checks._plan`, preventing `IndexError` crashes on 0D/1D LoRA tensors.
- Raised `HTTPError` for returned non-200 responses in `config.load_adapter_config` (fixing pooled `404`/`410`/`403` handling) and handled returned `405` HEAD responses in `header._url_exists`.
- Applied `--summary`, `--filter`, and `--limit` before renderer dispatch in `__main__.py`.
- Reordered `README.md` quickstart so wheel installs start with `txray inspect hf:...` and clearly labeled `python -m examples.demo` as source-checkout only.
- Gated `.github/workflows/release.yml` PyPI publishing on `cpu-and-packaging`, `peft`, and `verify-tag`.
- Added regression tests covering all findings.

## 2026-12-27 / 19 / Deep self-audit fixes (spurious zero-update delta, memory, socket race, bounded drains, HF traversal, index retries, CLI arg bounds)

- Fixed `exp_norm == 0` blind spot in `runtime._compare`: spurious changes when expected update is zero now fail loudly with `values` error instead of passing inside `rtol`. Also switched delta calculations to in-place `sub_()` to cut peak per-layer RAM during delta checks.
- Fixed concurrent `_connection_scope()` socket-closing race using reference-counted `_active_scopes`, bounded redirect/retry/HEAD drain reads to 64 KiB, closed redirect responses before reusing pooled connections, and evicted connections when `resp.will_close` or drain truncated.
- Rejected `.` and `..` path segments in `hf:` shorthand repo/revision strings while preserving `/` in branch refs (e.g., `refs/heads/main`).
- Switched `index._read_index()` to `_fetch_with_retry()` so remote indexes get consistent transient `429`/`502`/`503`/`504` retries.
- Wrapped remote `load_adapter_config()` and `hf:` discovery in `_connection_scope()` to prevent leaked keep-alive SSL sockets.
- Added `--limit >= 0` and `--workers >= 1` validation in `__main__.py`.
- Added regression tests covering every fix.

## 2026-12-27 / 20 / Second deep audit (MyPy blockers, URL whitespace, tied data_ptr, empty pattern guard, pattern-only scale)

- Fixed three guaranteed MyPy errors before first GitHub Actions run (`__main__._filter_tensors` `Iterable` annotation, `_add_subparser` helper narrowing `_TxrayParser`, and `index.inspect_index` `tensors: dict[str, Tensor]`).
- Rejected leading/trailing whitespace in `header.is_url()`.
- Checked `pa.shape == pb.shape and pa.data_ptr() == pb.data_ptr()` for the `untied` shared-storage diagnostic note so disjoint slices of one buffer are not mislabeled.
- Ignored empty string entries in `AdapterConfig._lookup_pattern()` and `matches_target()`.
- Allowed `verify_merge(..., scale=None)` with pattern-only `adapter_config.json` (falling through to per-layer scale lookup).
- Verified adversarial probe suite covering malformed JSON headers, BF16/FP16 `-1.0x`/`0.5x`/`0.8x`/`1.2x`/`2.0x` updates, overflow to `inf`, `rank=0`, 3D base, duplicate targets, Unicode keys, empty/bool/int/complex/meta tensors, and stale `AdamW`.

## 2026-12-27 / 21 / Fault-injection HTTP, concurrency, and 160-trial property fuzzing

- Ran a live fault-injection `ThreadingHTTPServer` suite (`HEAD 405->GET`, `404`/`410`/`403`/`200`, relative redirects, redirect loops, `file://` redirect refusal, missing `Location`, 200 KB redirect body drain, `Connection: close` redirect, `503` retries on both file and index, chunked index, weak ETag, `Content-Range: bytes 0-7/*`, 8-byte file, dropped keep-alive socket, 12-thread concurrent stress with 0 errors).
- Ran 160-trial randomized LoRA property fuzzing across `FP16`/`BF16`/`FP32`/`FP64`, rectangular shapes, `fan_in_fan_out`, native + FP32-accumulated merges (240 valid: 0 false positives, 5 rounding warnings; 632 broken skipped/reversed/doubled/half: 0 false negatives), plus single-element flips, transposed deltas, `0.75x`/`1.25x` scaling errors, and huge weight outliers.
- Stripped surrounding whitespace from `HF_TOKEN` and rejected embedded CR/LF header-injection characters in `header._auth_headers()`.

## 2026-12-27 / 22 / Final tester audit fixes (no-mutation deltas, partial lost_update_fraction, atomic socket detach)

- Replaced in-place `exp_f.sub_(base_f)` / `act_f.sub_(base_f)` in `runtime._compare()` with out-of-place subtraction so FP32/FP64 caller tensors are never mutated and diagnostics (`max_rel_diff`, `update_ratio`) stay exact.
- Added per-element `lost_update_fraction` detection in `runtime._compare()` with elementwise native-rounding filtering so unexplained 1–30% missing updates hard-fail across FP16, BF16, and FP32 while valid native rounding still passes/warns cleanly.
- Made `_connection_scope()` detach tracked connections atomically inside `_pool_lock` via `_detach_all_pooled_locked()` and close them outside the lock, eliminating the overlapping-entry socket-close race.
- Clarified `--strict` semantics in `README.md` and added regression tests for all three fixes.

## 2026-12-27 / 23 / Localized anomaly fractions, HF error messages, and optional-dependency guidance

- Added per-element `reversed_update_fraction`, `overapplied_update_fraction`, and `unexpected_update_fraction` diagnostics alongside `lost_update_fraction` in `runtime._compare()`, catching 1–10% localized doubled/reversed/unexpected updates while filtering `~1 ULP` native rounding noise.
- Updated `header._resolve_hf_url()` to report actionable messages for HTTP `401` (auth required / `HF_TOKEN`), `403` (access denied), and `429`/`5xx` (temporarily unavailable) instead of falling through to "No Safetensors file found".
- Added helpful `pip install "tensor-xray[verify]"` guidance when `verify_merge()` is invoked without optional verification dependencies.
- Explicitly documented approximate vs. exact (`--rtol 0 --atol 0`) verification behavior in `README.md`.

## 2026-12-27 / 24 / Real >8-shard LRU, multi-layer PEFT, subprocess CLI, and FP8 probes

- Tested 12-shard→12-shard and 12-shard→single-file `verify_merge()` (exercising `_CheckpointReader` LRU eviction past `max_open=8`), multi-layer PEFT with `rank_pattern`/`alpha_pattern`/`rsLoRA`/`missing_target_module`/`modules_to_save`, `weight_norm`, special Safetensors dtypes (`empty`, `scalar`, `U8`, `I32`, `BOOL`, `F8_E4M3`), real `gzip` config rejection, `HEAD 302->200`, and Unicode subprocess CLI cleanliness (`stderr == ''`, valid JSON).
- Fixed `verify_load()` crashing with `NotImplementedError` on FP8 tensors (`torch.isfinite` not implemented for `float8_*`) by checking finiteness/tolerances via `float32` and exact equality via `uint8` view.
- Added trillion-parameter (`T`) formatting in `__main__._fmt_params()`.

## 2026-12-27 / 25 / FP32 equivalent-merge false positives & strict JSON overflow protection

- Added `~1.5 ULP` accumulation-order tolerance for FP32/FP64 inside `runtime._compare()` auto-mode anomaly checks (preventing false positives on reversed rank summation and FP64 intermediate accumulation while still catching deliberate `2 * eps` errors), and respected explicit non-zero `rtol`/`atol` overrides.
- Added overflow-safe `_stable_norm()` (scaling by max abs entry in `float64`) and finite metric sanitization in `runtime.py`, plus `_sanitize_json()` + `json.dumps(..., allow_nan=False)` in `__main__.py` so huge finite FP32/FP64 values never emit non-standard `Infinity`/`NaN` JSON.
- Added regression tests covering 20 reversed/FP64-accumulated FP32 merges, explicit tolerance overrides, and huge finite `1e30` FP32 / `1e250` FP64 strict JSON output.

## 2026-12-27 / 26 / Final audit gaps (underapplied fraction, partial tolerance override, 12-shard LRU test)

- Added `underapplied_update_fraction` in `runtime._compute_diff_metrics()`, `_format_metrics()`, and `under_mask` in `runtime._compare()` to catch 1–20% localized half-applied updates across FP16/BF16/FP32/FP64.
- Added `respect_explicit_tol` parameter to `runtime._compare()` so `_verify_values()` only bypasses automatic anomaly checks when **both** `rtol` and `atol` are explicitly supplied (and at least one is non-zero). Supplying only `--atol 0` or only `--rtol 0` no longer silently disables anomaly detection.
- Renamed `test_verify_load_float8_buffer_and_12_shard_lru_eviction` to `test_verify_load_float8_buffer_and_trillion_params` and added permanent `test_12_shard_lru_eviction_and_cross_layout_merge` in `tests/test_runtime.py` covering 12-shard→12-shard, 12-shard→single-file, and corrupted final shard 11 after LRU eviction.

## 2026-12-27 / 27 / 0.1.0a5 release candidate (PEFT pattern precedence, verify_load edge cases, complex metrics, security parity)

- Verified PEFT 0.15.2 `peft.tuners.lora.model.get_pattern_key()` verbatim: first match in insertion order using `re.match(rf"(.*\.)?({key})$", key_to_match)`. Fixed `AdapterConfig._lookup_pattern()` to match that exact precedence instead of giving exact keys priority.
- Handled non-tensor extra state (`unsupported_state`), sparse/non-strided layouts (`unsupported_layout`), and quantized tensors (`unsupported_quantized`) cleanly in `runtime._compare()`.
- Preserved complex imaginary components in `runtime._compute_diff_metrics()` using `complex128` magnitude math (zero `ComplexWarning`, accurate diff metrics).
- Classified real PEFT `modules_to_save` saved modules (via `config.modules_to_save`) and `bias != "none"` trained biases as explicit `modules_to_save` / `bias_unsupported` warnings in `checks._plan()`.
- Bumped version to `0.1.0a5` (including all `21e7fdc` security hardening fixes not in published `0.1.0a4`), updated `bug_report.md`, `README.md`, `CHANGELOG.md`, and added unit + real PEFT regression tests.

## 2026-12-28 / 28 / 0.1.0a5 audit remediation (trained heads/bias verification, conflicting overlapping patterns, pip-audit CI)

- Added `checks._plan_merge()` + `_resolve_saved_target()` mapping `modules_to_save` and `bias="all"` trained tensors (handling `.base_layer.bias` and `.modules_to_save.<adapter>.`) to unique base keys. `verify_merge()` now verifies those tensors **directly** against the saved adapter values (valid merges return `[]`; omitted/corrupted trained heads or biases fail with `values` errors). Unmappable or mismatched saved tensors fail loudly with `error`.
- Added `AdapterConfig.overlapping_matches()` and `pattern_conflicts()` detecting conflicting overlapping `alpha_pattern`/`rank_pattern` keys and emitting `ambiguous_pattern` warnings (fails under `--strict`; explicit `--scale` disambiguates `alpha_pattern`). Verified against real PEFT `0.15.2` confirming `save_pretrained()` reorders `{'zblock.proj': 8, 'proj': 4}` to `{'proj': 4, 'zblock.proj': 8}`.
- Added `dependency-audit` (`pip-audit`) job to `.github/workflows/tests.yml` scanning resolved `.[cli,verify]` dependencies.

## 2026-12-28 / 29 / Adapter completeness, nested sequential heads, combined modules_to_save + bias="all"

- Probed real PEFT `0.15.2` exports for nested `nn.Sequential` heads and combined `modules_to_save` + `bias="all"` (which emit `.original_module.` frozen backups alongside both canonical and `.modules_to_save.` trained bias aliases).
- Fixed `checks._plan_merge()` with `_matches_saved_module()`, `_is_original_module_backup()`, extended `_resolve_saved_target()`, alias reconciliation, and completeness checks emitting `incomplete_adapter` errors whenever expected `modules_to_save` or `bias="all"` tensors are absent from the adapter.
- Added permanent regression tests in `tests/test_config_and_lora.py` and `integration/test_peft.py` covering nested sequential heads, combined flat/nested `modules_to_save` + `bias="all"`, omitted merge controls, and truncated/incomplete adapters.

## 2026-12-28 / 30 / Exhaustive self-audit fixes (alias consistency, bias validation, URL redaction, CRLF redirect, worker cap)

- Restored `copy_aliases` in `checks._plan_merge()` so `verify_merge()` rejects corrupted `.modules_to_save.` wrapper aliases that disagree with canonical keys.
- Validated `adapter_config.json` `bias` strictly in `{"none", "all", "lora_only"}`.
- Added `header._redact_url()` stripping query/fragment/userinfo from `header.py` and `config.py` error messages (prevents leaking signed URL tokens).
- Explicitly rejected control characters in HTTP redirect `Location` headers with `ValueError`, and capped remote `ThreadPoolExecutor` workers at `32` in `index.inspect_index()`.
- Added regression tests in `tests/test_security.py` and `integration/test_peft.py`.

## 2026-12-28 / 31 / Consolidated release-hardening pass (missing LoRA pairs, per-layer coverage, lazy modules)

- Fixed `checks._plan_merge()` so absent LoRA A/B matrices emit `no_pairs` error whenever LoRA configuration (`target_modules`/`peft_type="LORA"`/`r`) is declared, even if `modules_to_save` or trained biases remain.
- Added `exclude_modules`, `layers_to_transform`, and `layers_pattern` support in `config.py` + `AdapterConfig.expects_lora_module()` and per-layer `missing_target_layer` warnings in `checks._plan_merge()` (respecting intentional partial layer selections and avoiding false positives on `"all-linear"`).
- Guarded `runtime._compare()` with `torch.nn.parameter.is_lazy()` before `.shape` access to handle `LazyLinear`, `LazyBatchNorm1d`, and uninitialized checkpoint parameters cleanly (`uninitialized` finding).
- Added regression tests covering missing all LoRA pairs, missing individual layers (list + regex), intentional `layers_to_transform`/`exclude_modules`, JSON + text CLI default/`--strict` exit codes, and lazy PyTorch modules.

## 2026-12-28 / 32 / 0.1.0a6 release candidate (post-deployment audit fixes)

- Aligned `AdapterConfig._layer_selected_status()` with PEFT `check_target_module_exists()`: empty `layers_to_transform` is unrestricted, unspecified `layers_pattern` matches any container segment (incl. top-level `stages.0.proj`), and undeterminable layer indices return `None` (`inconclusive_coverage`).
- Added bidirectional coverage validation in `checks._plan_merge()` reporting `unexpected_target_layer` warnings when saved LoRA pairs contradict `exclude_modules` or `layers_to_transform`.
- Guarded `verify_load()` tied-weight diagnostics against lazy parameters, meta-device tensors, nested tensors, non-strided/sparse layouts, and zero-element tensors (fixing `RuntimeError` crashes and spurious `"share storage"` notes).
- Added permanent regression tests in `tests/test_config_and_lora.py` and `tests/test_validation.py` covering custom containers, empty layer selection, bidirectional contradictions, JSON/text CLI exit codes, and ordinary/lazy/sparse/empty/meta/aliased tied parameters.
- Bumped version to `0.1.0a6` (leaving published `0.1.0a5` untouched).

## 2026-12-28 / 33 / 0.1.0a7 release candidate (unexpected module types, nested numbered containers, regex validation, GIF refresh)

- Checked saved LoRA pairs against full `target_modules` specs in `checks._plan_merge()` so undeclared or regex-contradicting module types emit `unexpected_target_layer` warnings (exit `1` under `--strict`).
- Switched `AdapterConfig._layer_selected_status()` to greedy `re.match(r"(?:.*\.)?[^.]+\.(\d+)\.", key)` matching PEFT `0.15.2` for nested numbered containers (`encoder.layers.0.units.1.proj`) and verified against real PEFT `merge_and_unload()`.
- Added `_validate_module_regex()` in `config._parse_config_dict()` so malformed or unsafe `target_modules`/`exclude_modules` regexes fail loudly (exit `2` JSON error).
- Fixed `header._redact_url()` on non-numeric ports, rejected control chars in `hf:` specs before `.strip()`, deleted the local-only obsolete `refs/original/refs/heads/main` backup ref (never pushed to GitHub), refreshed `assets/demo.gif` to `v0.1.0a7`, and added permanent unit + real PEFT regression tests.
- Bumped version to `0.1.0a7` (leaving published `0.1.0a6` untouched).
