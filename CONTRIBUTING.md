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
