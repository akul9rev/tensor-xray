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
    _abort_response,
    _connection_scope,
    _content_encoding,
    _fetch_with_retry,
    _redact_url,
    _reject_json_constant,
    _unique,
    is_hf_spec,
    is_url,
    resolve_source,
)

_MAX_PATTERN_LEN = 256
_MAX_MODULE_REGEX_LEN = 512
_MAX_PATTERN_ENTRIES = 4096
_MAX_TARGET_MODULES = 16384
_MAX_REGEX_QUANTIFIERS = 3
_LARGE_REPEAT_RE = re.compile(r"\{\s*(\d+)(?:\s*,\s*(\d*))?\s*\}")
_UNSAFE_REGEX_FEATURE_RE = re.compile(r"\\[1-9]|\(\?(?:P=|[=!<#])")


def _is_quantifier_start(pattern: str, idx: int) -> bool:
    if idx >= len(pattern):
        return False
    ch = pattern[idx]
    if ch in {"+", "*"}:
        return True
    if ch == "{":
        return _LARGE_REPEAT_RE.match(pattern, idx) is not None
    return False


def _is_safe_regex(pattern: str) -> bool:
    """Screen regex patterns against ReDoS (nested/excessive quantifiers, backrefs, lookarounds)."""
    if len(pattern) > _MAX_PATTERN_LEN:
        return False
    if _UNSAFE_REGEX_FEATURE_RE.search(pattern):
        return False
    for match in _LARGE_REPEAT_RE.finditer(pattern):
        lo = int(match[1])
        hi = int(match[2]) if match[2] else lo
        if lo > 100 or hi > 100:
            return False
    stack: list[dict[str, bool]] = []
    in_class = False
    quant_count = 0
    unbounded_count = 0
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
            i += 1
            continue
        if ch == "[":
            in_class = True
            i += 1
            continue
        if ch == "(":
            if stack:
                stack[-1]["has_group"] = True
            stack.append({"has_quant": False, "has_alt": False, "has_group": False})
            i += 1
            continue
        if ch == ")":
            if stack:
                info = stack.pop()
                if _is_quantifier_start(pattern, i + 1):
                    if info["has_quant"] or info["has_alt"] or info["has_group"]:
                        return False
                    if stack:
                        stack[-1]["has_quant"] = True
                elif info["has_quant"] and stack:
                    stack[-1]["has_quant"] = True
            i += 1
            continue
        if ch in {"+", "*", "?"}:
            # Ignore non-capturing group marker "(?:" and lazy modifier "?*" / "+?"
            is_non_capturing = ch == "?" and i > 0 and pattern[i - 1] == "("
            is_lazy_mod = ch == "?" and i > 0 and pattern[i - 1] in {"+", "*", "}", "?"}
            if not is_non_capturing and not is_lazy_mod:
                quant_count += 1
                if ch in {"+", "*"}:
                    unbounded_count += 1
                if quant_count > _MAX_REGEX_QUANTIFIERS or unbounded_count > 2:
                    return False
                if stack:
                    stack[-1]["has_quant"] = True
        elif ch == "{":
            m = _LARGE_REPEAT_RE.match(pattern, i)
            if m is not None:
                quant_count += 1
                lo = int(m[1])
                hi = int(m[2]) if m[2] else lo
                if m[2] != "" or m.group(0).endswith(",}") or hi - lo > 1:
                    unbounded_count += 1
                if quant_count > _MAX_REGEX_QUANTIFIERS or unbounded_count > 2:
                    return False
                if stack:
                    stack[-1]["has_quant"] = True
                i = m.end()
                continue
        elif ch == "|" and stack:
            stack[-1]["has_alt"] = True
        i += 1
    return True


def _validate_module_regex(field_name: str, spec: tuple[str, ...] | str | None) -> None:
    if isinstance(spec, str) and spec and spec != "all-linear":
        if not _is_safe_regex(spec):
            raise ValueError(
                f"adapter_config.json field {field_name!r} contains an unsafe regex pattern"
            )
        try:
            re.compile(spec)
        except re.error as exc:
            raise ValueError(
                f"adapter_config.json field {field_name!r} contains an invalid regex: {exc}"
            ) from exc


def _validate_pattern_key(field_name: str, pattern: str) -> None:
    if len(pattern) > _MAX_PATTERN_LEN:
        raise ValueError(
            f"adapter_config.json {field_name} key exceeds {_MAX_PATTERN_LEN} characters"
        )
    if not _is_safe_regex(pattern):
        raise ValueError(
            f"adapter_config.json {field_name} contains an unsafe regex pattern: {pattern!r}"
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
    exclude_modules: tuple[str, ...] | str | None = None
    layers_to_transform: tuple[int, ...] | int | None = None
    layers_pattern: tuple[str, ...] | str | None = None
    modules_to_save: tuple[str, ...] = ()
    rank_pattern: dict[str, int] = field(default_factory=dict)
    alpha_pattern: dict[str, float] = field(default_factory=dict)

    def overlapping_matches(
        self, table: dict[str, Any], module: str
    ) -> list[tuple[str, Any]]:
        """Return all matching (pattern, value) pairs for module in insertion order."""
        clean = module.removeprefix("base_model.model.")
        matches: list[tuple[str, Any]] = []
        for pattern, value in table.items():
            if not pattern:
                continue
            matched = clean == pattern or clean.endswith("." + pattern)
            if not matched:
                if not _is_safe_regex(pattern) or len(clean) > _MAX_MODULE_REGEX_LEN:
                    continue
                try:
                    regex = (
                        pattern
                        if pattern.startswith(("^", ".*"))
                        else rf"(?:.*\.)?(?:{pattern})"
                    )
                    matched = re.fullmatch(regex, clean) is not None
                except re.error:
                    continue
            if matched:
                matches.append((pattern, value))
        return matches

    def _lookup_pattern(self, table: dict[str, Any], module: str) -> Any:
        """Match PEFT get_pattern_key semantics: first matching key in insertion order wins."""
        matches = self.overlapping_matches(table, module)
        if matches:
            return matches[0][1]
        clean = module.removeprefix("base_model.model.")
        if clean in table:
            return table[clean]
        if module in table:
            return table[module]
        return None

    def pattern_conflicts(self, module: str) -> list[tuple[str, list[tuple[str, Any]]]]:
        """Return overlapping pattern fields whose matching keys assign conflicting values."""
        conflicts: list[tuple[str, list[tuple[str, Any]]]] = []
        for field_name, table in (
            ("alpha_pattern", self.alpha_pattern),
            ("rank_pattern", self.rank_pattern),
        ):
            if len(table) < 2:
                continue
            matches = self.overlapping_matches(table, module)
            if len({value for _, value in matches}) > 1:
                conflicts.append((field_name, matches))
        return conflicts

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
        if not target:
            return False
        clean = module.removeprefix("base_model.model.")
        if clean == target or clean.endswith("." + target):
            return True
        return module == target or module.endswith("." + target)

    def _matches_module_spec(
        self, spec: tuple[str, ...] | str | None, module: str
    ) -> bool:
        if spec is None:
            return False
        clean = module.removeprefix("base_model.model.")
        if isinstance(spec, tuple):
            return any(self.matches_target(item, clean) for item in spec if item)
        if not spec or spec == "all-linear":
            return False
        if not _is_safe_regex(spec) or len(clean) > _MAX_MODULE_REGEX_LEN:
            return False
        try:
            return re.fullmatch(spec, clean) is not None
        except re.error:
            return False

    def is_excluded_module(self, module: str) -> bool:
        """Return True when module matches exclude_modules."""
        return self._matches_module_spec(self.exclude_modules, module)

    def _layer_selected_status(self, module: str) -> bool | None:
        """Return True if selected, False if excluded by layer index, None if inconclusive."""
        if self.layers_to_transform is None:
            return True
        if isinstance(self.layers_to_transform, tuple) and not self.layers_to_transform:
            # PEFT treats an empty layers_to_transform list as unrestricted.
            return True
        selected = (
            {self.layers_to_transform}
            if isinstance(self.layers_to_transform, int)
            else set(self.layers_to_transform)
        )
        clean = module.removeprefix("base_model.model.")
        key = clean + "."
        has_explicit_pattern = bool(
            (isinstance(self.layers_pattern, tuple) and self.layers_pattern)
            or (isinstance(self.layers_pattern, str) and self.layers_pattern)
        )
        if not has_explicit_pattern:
            # Match PEFT's greedy regex fallback (`r".*\.[^.]*\.(\d+)\."`), also supporting
            # top-level containers such as `stages.0.proj`.
            m = re.match(r"(?:.*\.)?[^.]+\.(\d+)\.", key)
            if m is None:
                return None
            return int(m[1]) in selected
        patterns = (
            self.layers_pattern
            if isinstance(self.layers_pattern, tuple)
            else (self.layers_pattern,)
            if isinstance(self.layers_pattern, str)
            else ()
        )
        for pat in patterns:
            if not pat:
                continue
            m = re.match(rf"(?:.*\.)?{re.escape(pat)}\.(\d+)\.", key)
            if m is not None:
                return int(m[1]) in selected
        return None

    def _layer_selected(self, module: str) -> bool:
        return self._layer_selected_status(module) is True

    def is_exact_target_module(self, module: str) -> bool:
        if not isinstance(self.target_modules, tuple):
            return False
        clean = module.removeprefix("base_model.model.")
        return clean in self.target_modules or module in self.target_modules

    def lora_coverage_status(self, module: str) -> bool | None:
        """Return True if LoRA is expected, False if not expected, None if inconclusive."""
        if not self.target_modules or self.target_modules == "all-linear":
            return False
        if self.is_excluded_module(module):
            return False
        if not self._matches_module_spec(self.target_modules, module):
            return False
        if self.is_exact_target_module(module):
            return True
        return self._layer_selected_status(module)

    def expects_lora_module(self, module: str) -> bool:
        """Return True when concrete target_modules/layers/exclude settings expect LoRA on module."""
        return self.lora_coverage_status(module) is True


def _opt_bool(data: dict[str, Any], key: str) -> bool:
    if key not in data or data[key] is None:
        return False
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"adapter_config.json field {key!r} must be a boolean")  # noqa: TRY004 - malformed config data
    return value


def _opt_str(data: dict[str, Any], key: str, default: str | None = None) -> str | None:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if not isinstance(value, str):
        raise ValueError(f"adapter_config.json field {key!r} must be a string")  # noqa: TRY004 - malformed config data
    return value


def _opt_pos_int(data: dict[str, Any], key: str) -> int | None:
    if key not in data or data[key] is None:
        return None
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"adapter_config.json field {key!r} must be a positive integer"
        )
    return int(value)


def _opt_pos_float(data: dict[str, Any], key: str) -> float | None:
    if key not in data or data[key] is None:
        return None
    value = data[key]
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"adapter_config.json field {key!r} must be a finite positive number"
        )
    return float(value)


def _opt_str_or_list(data: dict[str, Any], key: str) -> tuple[str, ...] | str | None:
    raw = data.get(key)
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
        if len(raw) > _MAX_TARGET_MODULES:
            raise ValueError(
                f"adapter_config.json field {key!r} exceeds {_MAX_TARGET_MODULES} entries"
            )
        return tuple(raw)
    raise ValueError(
        f"adapter_config.json field {key!r} must be a string or list of strings"
    )


def _opt_int_or_list(data: dict[str, Any], key: str) -> tuple[int, ...] | int | None:
    raw = data.get(key)
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return int(raw)
    if isinstance(raw, list) and all(
        isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in raw
    ):
        return tuple(int(x) for x in raw)
    raise ValueError(
        f"adapter_config.json field {key!r} must be a non-negative integer or list of integers"
    )


def _parse_config_dict(data: Any) -> AdapterConfig:
    if not isinstance(data, dict):
        raise ValueError("adapter_config.json must be a JSON object")  # noqa: TRY004 - malformed config data
    targets = _opt_str_or_list(data, "target_modules")
    exclude_modules = _opt_str_or_list(data, "exclude_modules")
    layers_to_transform = _opt_int_or_list(data, "layers_to_transform")
    layers_pattern = _opt_str_or_list(data, "layers_pattern")
    _validate_module_regex("target_modules", targets)
    _validate_module_regex("exclude_modules", exclude_modules)
    raw_save = data.get("modules_to_save")
    if raw_save is None:
        modules_to_save: tuple[str, ...] = ()
    elif isinstance(raw_save, list) and all(isinstance(x, str) for x in raw_save):
        modules_to_save = tuple(raw_save)
    else:
        raise ValueError(
            "adapter_config.json field 'modules_to_save' must be a list of strings"
        )
    raw_rank_pattern = data.get("rank_pattern")
    rank_pattern: dict[str, int] = {}
    if raw_rank_pattern is not None:
        if not isinstance(raw_rank_pattern, dict):
            raise ValueError(
                "adapter_config.json field 'rank_pattern' must be a JSON object"
            )
        if len(raw_rank_pattern) > _MAX_PATTERN_ENTRIES:
            raise ValueError(
                f"adapter_config.json field 'rank_pattern' exceeds {_MAX_PATTERN_ENTRIES} entries"
            )
        for k, v in raw_rank_pattern.items():
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise ValueError(
                    f"adapter_config.json rank_pattern[{k!r}] must be a positive integer"
                )
            _validate_pattern_key("rank_pattern", str(k))
            rank_pattern[str(k)] = int(v)
    raw_alpha_pattern = data.get("alpha_pattern")
    alpha_pattern: dict[str, float] = {}
    if raw_alpha_pattern is not None:
        if not isinstance(raw_alpha_pattern, dict):
            raise ValueError(
                "adapter_config.json field 'alpha_pattern' must be a JSON object"
            )
        if len(raw_alpha_pattern) > _MAX_PATTERN_ENTRIES:
            raise ValueError(
                f"adapter_config.json field 'alpha_pattern' exceeds {_MAX_PATTERN_ENTRIES} entries"
            )
        for k, v in raw_alpha_pattern.items():
            if (
                not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(v)
                or v <= 0
            ):
                raise ValueError(
                    f"adapter_config.json alpha_pattern[{k!r}] must be a finite positive number"
                )
            _validate_pattern_key("alpha_pattern", str(k))
            alpha_pattern[str(k)] = float(v)
    bias_val = _opt_str(data, "bias", default="none") or "none"
    if bias_val not in {"none", "all", "lora_only"}:
        raise ValueError(
            f"adapter_config.json field 'bias' must be one of 'none', 'all', or 'lora_only' (got {bias_val!r})"
        )
    return AdapterConfig(
        peft_type=_opt_str(data, "peft_type"),
        base_model_name_or_path=_opt_str(data, "base_model_name_or_path"),
        r=_opt_pos_int(data, "r"),
        lora_alpha=_opt_pos_float(data, "lora_alpha"),
        use_rslora=_opt_bool(data, "use_rslora"),
        use_dora=_opt_bool(data, "use_dora"),
        fan_in_fan_out=_opt_bool(data, "fan_in_fan_out"),
        bias=bias_val,
        target_modules=targets,
        exclude_modules=exclude_modules,
        layers_to_transform=layers_to_transform,
        layers_pattern=layers_pattern,
        modules_to_save=modules_to_save,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )


def load_adapter_config(source: str | Path) -> AdapterConfig:
    """Load an adapter_config.json from a local file, directory, URL, or hf: spec."""
    text = str(source)
    with _connection_scope():
        if is_hf_spec(text):
            resolved = resolve_source(text)
            text = urljoin(resolved, "adapter_config.json")
        if is_url(text):
            status, headers, resp = _fetch_with_retry(
                text, {"Accept-Encoding": "identity"}
            )
            completed = False
            try:
                if status != 200:
                    raise HTTPError(
                        _redact_url(text),
                        status,
                        f"HTTP {status} fetching adapter_config.json",
                        headers,
                        None,
                    )
                if _content_encoding(headers) != "identity":
                    raise ValueError(
                        f"Expected uncompressed 200 response for {_redact_url(text)!r}"
                    )
                raw = resp.read(LIMIT + 1)
                completed = len(raw) <= LIMIT
            finally:
                if completed:
                    resp.close()
                else:
                    _abort_response(resp)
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
        with _connection_scope():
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
