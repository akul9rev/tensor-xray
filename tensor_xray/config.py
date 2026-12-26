"""Read optional PEFT adapter_config.json files (stdlib-only, local or remote)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urljoin

from .header import (
    LIMIT,
    _content_encoding,
    _fetch_with_retry,
    _reject_json_constant,
    _unique,
    is_hf_spec,
    is_url,
    resolve_source,
)


@dataclass(frozen=True)
class AdapterConfig:
    peft_type: str | None = None
    base_model_name_or_path: str | None = None
    r: int | None = None
    lora_alpha: float | None = None
    use_rslora: bool = False
    use_dora: bool = False
    fan_in_fan_out: bool = False
    bias: str = "none"
    target_modules: tuple[str, ...] | str | None = None
    modules_to_save: tuple[str, ...] = ()
    rank_pattern: dict[str, int] = field(default_factory=dict)
    alpha_pattern: dict[str, float] = field(default_factory=dict)

    def _lookup_pattern(self, table: dict[str, Any], module: str) -> Any:
        clean = module.removeprefix("base_model.model.")
        if clean in table:
            return table[clean]
        if module in table:
            return table[module]
        for pattern, value in table.items():
            if clean.endswith("." + pattern) or module.endswith("." + pattern):
                return value
            try:
                if re.fullmatch(pattern, clean) or re.fullmatch(
                    rf".*\.{pattern}", clean
                ):
                    return value
            except re.error:
                continue
        return None

    def expected_rank(self, module: str) -> int | None:
        override = self._lookup_pattern(self.rank_pattern, module)
        if override is not None:
            return int(override)
        return self.r

    def scale_for(self, module: str, actual_rank: int | None = None) -> float | None:
        """Compute effective LoRA scaling factor (handles rsLoRA & pattern overrides)."""
        alpha_val = self._lookup_pattern(self.alpha_pattern, module)
        alpha = float(alpha_val) if alpha_val is not None else self.lora_alpha
        rank = self.expected_rank(module)
        if (
            actual_rank is not None
            and self._lookup_pattern(self.rank_pattern, module) is None
        ):
            rank = actual_rank if rank is None else rank
        if alpha is None or rank is None or rank <= 0:
            return None
        denom = math.sqrt(rank) if self.use_rslora else float(rank)
        return alpha / denom

    def matches_target(self, target: str, module: str) -> bool:
        clean = module.removeprefix("base_model.model.")
        if clean == target or clean.endswith("." + target):
            return True
        return module == target or module.endswith("." + target)


def _parse_config_dict(data: Any) -> AdapterConfig:
    if not isinstance(data, dict):
        raise ValueError("adapter_config.json must be a JSON object")  # noqa: TRY004 - malformed config data
    raw_targets = data.get("target_modules")
    targets: tuple[str, ...] | str | None
    if isinstance(raw_targets, list) and all(isinstance(x, str) for x in raw_targets):
        targets = tuple(raw_targets)
    elif isinstance(raw_targets, str):
        targets = raw_targets
    else:
        targets = None
    raw_save = data.get("modules_to_save")
    modules_to_save = (
        tuple(x for x in raw_save if isinstance(x, str))
        if isinstance(raw_save, list)
        else ()
    )
    raw_r = data.get("r")
    r = (
        int(raw_r)
        if isinstance(raw_r, int) and not isinstance(raw_r, bool) and raw_r > 0
        else None
    )
    raw_alpha = data.get("lora_alpha")
    lora_alpha = (
        float(raw_alpha)
        if isinstance(raw_alpha, (int, float))
        and not isinstance(raw_alpha, bool)
        and math.isfinite(raw_alpha)
        and raw_alpha > 0
        else None
    )
    rank_pattern = (
        {
            str(k): int(v)
            for k, v in (data.get("rank_pattern") or {}).items()
            if isinstance(v, int) and not isinstance(v, bool) and v > 0
        }
        if isinstance(data.get("rank_pattern"), dict)
        else {}
    )
    alpha_pattern = (
        {
            str(k): float(v)
            for k, v in (data.get("alpha_pattern") or {}).items()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0
        }
        if isinstance(data.get("alpha_pattern"), dict)
        else {}
    )
    base_name = data.get("base_model_name_or_path")
    peft_type = data.get("peft_type")
    return AdapterConfig(
        peft_type=peft_type if isinstance(peft_type, str) else None,
        base_model_name_or_path=base_name if isinstance(base_name, str) else None,
        r=r,
        lora_alpha=lora_alpha,
        use_rslora=bool(data.get("use_rslora", False)),
        use_dora=bool(data.get("use_dora", False)),
        fan_in_fan_out=bool(data.get("fan_in_fan_out", False)),
        bias=str(data.get("bias", "none")),
        target_modules=targets,
        modules_to_save=modules_to_save,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )


def load_adapter_config(source: str | Path) -> AdapterConfig:
    """Load an adapter_config.json from a local file, directory, URL, or hf: spec."""
    text = str(source)
    if is_hf_spec(text):
        resolved = resolve_source(text)
        text = urljoin(resolved, "adapter_config.json")
    if is_url(text):
        status, headers, resp = _fetch_with_retry(text, {"Accept-Encoding": "identity"})
        try:
            if status != 200 or _content_encoding(headers) != "identity":
                raise ValueError(f"Expected uncompressed 200 response for {text!r}")
            raw = resp.read(LIMIT + 1)
        finally:
            resp.close()
    else:
        path = Path(text)
        if path.is_dir():
            path = path / "adapter_config.json"
        with path.open("rb") as stream:
            raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("adapter_config.json exceeds 16 MiB")
    try:
        data = json.loads(
            raw.decode("utf8"),
            object_pairs_hook=_unique,
            parse_constant=_reject_json_constant,
        )
    except RecursionError as exc:
        raise ValueError("Excessive JSON nesting in adapter_config.json") from exc
    return _parse_config_dict(data)


def discover_adapter_config(adapter_source: str | Path) -> AdapterConfig | None:
    """Locate a sibling adapter_config.json. Return None only if absent; raise if invalid."""
    text = str(adapter_source)
    if is_hf_spec(text):
        resolved = resolve_source(text)
        candidate = urljoin(resolved, "adapter_config.json")
        try:
            return load_adapter_config(candidate)
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if code in {404, 410}:
                return None
            raise
    if is_url(text):
        candidate = urljoin(text, "adapter_config.json")
        try:
            return load_adapter_config(candidate)
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if code in {404, 410}:
                return None
            raise
    path = Path(text)
    cfg = (path if path.is_dir() else path.parent) / "adapter_config.json"
    if not cfg.exists():
        return None
    return load_adapter_config(cfg)
