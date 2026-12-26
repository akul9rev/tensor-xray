# Contributing to Tensor X-Ray

Read README.md for the demo and CONTEXT.md for the design and current limitations. Pick a small task from the handoff section. Agree on file ownership with collaborators before starting overlapping changes.

1. Use a branch such as `test/adapter-ranks`. Use a virtual environment and install `python -m pip install -e ".[cli,verify,dev]"`.
2. Reproduce the issue with a tiny synthetic fixture. Include a known-good case. Keep private model data, access tokens and generated weights out of Git.
3. Make the smallest change that explains the result. Keep torch optional for metadata-only paths.
4. Run the commands below and record outcomes. Add a dated entry to CONTEXT.md. Update README.md when behaviour changes.
5. Explain the failure, fix, limitations and test evidence in your pull request. Include before and after output for CLI changes.

```sh
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

## Context entry template

- Date, author, branch and goal
- Starting behaviour and a command to reproduce it
- Files changed, design decision and alternatives
- Test environment, commands, observed results and failures
- Remaining uncertainty and next step for another contributor

## Alpha release checks

Run `python release_check.py` from the checkout or extracted source distribution.
Use Python 3.11 or 3.13 with venv and internet access. Allow space for CPU
PyTorch, PEFT and build tools. The command uses temporary environments and
a temporary source copy. It runs the pinned HTTP test, Ruff, build, Twine,
clean wheel installation, unit suite, demo and PEFT integration. A failed
step returns a nonzero final status. The script never uploads packages.
For both Windows and Linux packaging and the Python version matrix, the
manual **Alpha release checks** workflow includes the CPU workflow.

## Optional integration checks

Run these separately from the unit suite, or use the manual **Alpha release checks** workflow. The remote check reads the index and shard headers for a pinned Qwen2.5-7B-Instruct revision. It checks the tensor count, payload size and a projection with both matching and incorrect adapter widths. It requires public HTTPS access and byte ranges.

```sh
python -m unittest integration.test_remote -v
```

The PEFT check uses a temporary CPU model. It exports a rank-two adapter, checks a wrong-width base and verifies both a real merge and a skipped merge. No pretrained model is needed. Use a separate Python 3.11 environment with CPU PyTorch installed.

```sh
python -m pip install ".[verify]" peft==0.15.2 transformers==4.51.3
python -m unittest integration.test_peft -v
```
