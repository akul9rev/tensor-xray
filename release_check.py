"""Run the alpha release checks in temporary environments. Never publish."""

import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def interpreter(folder):
    venv.EnvBuilder(with_pip=True).create(folder)
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(folder):
    failures = []
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(key, None)
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    source = folder / "source"
    source.mkdir()
    for name in ("tensor_xray", "tests", "integration", "examples"):
        (source / name).mkdir()
        for module in (ROOT / name).glob("*.py"):
            shutil.copy2(module, source / name / module.name)
    for name in (
        "pyproject.toml",
        "MANIFEST.in",
        "README.md",
        "CHANGELOG.md",
        "SECURITY.md",
        "CONTEXT.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "release_check.py",
    ):
        shutil.copy2(ROOT / name, source / name)
    py_typed = ROOT / "tensor_xray" / "py.typed"
    if py_typed.is_file():
        shutil.copy2(py_typed, source / "tensor_xray" / "py.typed")

    def check(label, *command, cwd=source, offline=False):
        print(f"\n--- {label} ---", flush=True)
        settings = env | {"HF_HUB_OFFLINE": "1"} if offline else env
        try:
            subprocess.run(command, cwd=cwd, env=settings, check=True, timeout=1200)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"{label} failed ({exc})", flush=True)
            failures.append(label)
            return False
        return True

    py = interpreter(folder / "checks")
    pip = (py, "-m", "pip", "install", "--retries", "1", "--timeout", "30")
    check("Pinned checkpoint", py, "-m", "unittest", "integration.test_remote", "-v")
    if check("Build tools", *pip, "build", "twine", "ruff"):
        check("Lint", py, "-m", "ruff", "check", ".")
        check("Format", py, "-m", "ruff", "format", "--check", ".")
        if check("Build", py, "-m", "build"):
            files = sorted((source / "dist").iterdir())
            check("Metadata", py, "-m", "twine", "check", "--strict", *files)
            clean = interpreter(folder / "clean")
            wheel = next(f for f in files if f.suffix == ".whl")
            if check("Install", clean, "-m", "pip", "install", "--no-index", wheel):
                check(
                    "Installed CLI",
                    clean,
                    "-I",
                    "-m",
                    "tensor_xray",
                    "--help",
                    cwd=folder,
                )
                check("Dependencies", clean, "-m", "pip", "check", cwd=folder)
    if check(
        "CPU PyTorch",
        *pip,
        "torch",
        "--index-url",
        "https://download.pytorch.org/whl/cpu",
    ) and check("Runtime dependencies", *pip, ".[cli,verify]"):
        check("Unit suite", py, "-m", "unittest", "discover", "-s", "tests", "-v")
        check("Demo", py, "-m", "examples.demo")
        if check("PEFT dependencies", *pip, "peft==0.15.2", "transformers==4.51.3"):
            check(
                "PEFT export",
                py,
                "-m",
                "unittest",
                "integration.test_peft",
                "-v",
                offline=True,
            )
    if failures:
        print("Incomplete checks. Failed steps:", ", ".join(failures))
        print("Dependent steps were not run.")
        return 1
    print("All checks passed on", sys.platform)
    return 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        sys.exit(run(Path(tmp)))
