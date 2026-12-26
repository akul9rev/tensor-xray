# Tensor X-Ray

**Will the adapter fit? Did the update reach the model?**

Inspect local or remote Safetensors files, check linear LoRA dimensions and verify the values loaded into a PyTorch model. The metadata commands use the Python standard library. Numerical checks run locally and need PyTorch.

**Local alpha 0.1.0a2 · Python 3.10+ · MIT** | [Engineering log](CONTEXT.md) | [Contributing](CONTRIBUTING.md)

## Try it offline

From the unpacked source directory, use an active virtual environment. The demo creates a fresh folder and refuses to overwrite one. Supply another folder name to rerun it.

```sh
python -m pip install -e ".[cli,verify]"
python -m examples.demo demo-files
txray inspect demo-files/base.safetensors
txray lora demo-files/base.safetensors demo-files/adapter.safetensors
txray merge demo-files/base.safetensors demo-files/adapter.safetensors demo-files/merged.safetensors --scale 1
```

Now change the last filename to `demo-files/skipped.safetensors`. The headers still match, but the update is missing. Expect a `values` finding for `proj.weight` and exit code 1.

The demo also gives a shared embedding and output layer conflicting checkpoint values. PyTorch accepts every key. Tensor X-Ray shows which entry lost its value.

## Inspect a split model or adapter

A large model often ships as several files and a JSON index. Give the index to
`inspect`, `diff` or `lora` wherever you would use one Safetensors file. The
offline demo above writes the same adapter in both formats. Try these after
running it.

```sh
txray inspect demo-files/adapter.safetensors.index.json --json
txray diff demo-files/adapter.safetensors demo-files/adapter.safetensors.index.json --json
txray lora demo-files/base.safetensors demo-files/adapter.safetensors.index.json --json
```

Expect two tensors and no structural differences or LoRA issues. To inspect a
split base model, use its `model.safetensors.index.json` path or direct URL.
The Python entry point is still `inspect(source)`.

The reader fetches the index once and reads the eight-byte prefix and header
of each referenced shard. For two remote shards this means five requests before
redirects. Both byte totals include the index once. The reader checks the
`weight_map` against every referenced header and reports missing, duplicated,
misplaced or unlisted tensors. It cannot discover files absent from the index
or prove the values are correct. It does not use optional `metadata.total_size`
as evidence.

Use trusted, revision-pinned URLs. Each shard is resolved beside the original
index URL, without copying URL query parameters. Local shard targets must
resolve to regular files in the same directory. Use plain ASCII sibling names
such as `model-00001-of-00002.safetensors`. Subdirectories are unsupported.
The limits are 256 shards, 16 MiB per header and 16 MiB for the index. Combined
memory usage depends on the number of tensors. Numerical `merge` still needs
three separate local, unsharded files.

## Inspect a remote model

For metadata only, install with `python -m pip install .` or run `python -m tensor_xray` in the source directory. The optional `cli` extra adds Rich tables.

```sh
txray inspect https://huggingface.co/google-bert/bert-base-uncased/resolve/main/model.safetensors --json
```

A live run on 25 December 2026 read **24,056 bytes** to describe **206 tensors** in a **440,449,768-byte** file. These are header and prefix bytes returned to the reader. Network overhead, process memory and elapsed time are separate measurements. The main branch can change. Pin a commit in the URL for repeatable comparisons.

| Command | What it checks | Inputs |
| --- | --- | --- |
| `txray inspect FILE` | Names, dimensions, dtype, offsets and declared file size | Path or direct HTTP(S) file URL |
| `txray diff BEFORE AFTER` | Added, removed or structurally changed tensors | Paths or URLs |
| `txray lora BASE ADAPTER` | Matching targets and dimensions for B × A | Paths or URLs |
| `txray merge BASE ADAPTER MERGED --scale 2` | Numerical agreement with W + 2 × B × A and unchanged other weights | Local single files only |

Append `--json` to any command. Exit codes are **0** for a clean check, **1** for findings or differences, and **2** for invalid input or a read error. A structural diff can be empty even when values differ.

## Audit a live model

Use a complete, independent tensor snapshot. Passing the live model's own state dictionary can conceal errors because it can share storage. In this example the caller supplies the model and its current optimizer.

```python
from safetensors.torch import load_file
from tensor_xray import verify_load


def audit(model, optimizer, path):
    expected = load_file(path, device="cpu")
    findings = verify_load(model, expected, optimizer)
    for issue in findings:
        print(issue.code, issue.tensor, issue.detail)
    return findings
```

Pass `tied=[("embed.weight", "head.weight")]` if these names must reference the same Parameter. Values are compared exactly by default. Use explicit `rtol` and `atol` for floating-point tolerances. A stale optimizer finding means a referenced parameter is absent from the model. This check cannot detect reordered momentum buffers.

## Boundaries

- Safetensors files and `.safetensors.index.json` indexes only. No GGUF, ONNX, pickle, private Hub authentication or GPU memory prediction. Only use trusted URLs. Servers must honor byte ranges. Header limit is 16 MiB.
- Linear adapters use `<module>.lora_A.weight` and `<module>.lora_B.weight`. One optional `base_model.model.` prefix is recognized. Quantized, convolutional, mixed-rank scaling schemes and DoRA merges are outside this version.
- Supply the actual uniform scale, typically alpha divided by rank. Merge checks read tensor values and can need several copies of the largest layer. They use float32 arithmetic for lower precision weights and float64 for F64 bases. Different rounding strategies may give differences. Python defaults are rtol 1e-5 and atol 1e-6 for updated weights.
- Live verification assumes a dense tensor-only state dictionary with matching names, dtypes and keys. Some exports deliberately omit shared aliases. Inspect findings before treating them as bugs.
- A shape match says nothing about the training data, correct base revision or model quality. This tool does not scan for malware.

## Work with us

Start with [CONTEXT.md](CONTEXT.md) for the current handoff. See [CONTRIBUTING.md](CONTRIBUTING.md) for the test workflow. The project is under the [MIT license](LICENSE).
