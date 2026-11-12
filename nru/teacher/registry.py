"""Model-registry backed validation for RunningHub standard model APIs.

The public registry is the single source of truth for endpoint names, parameter
names, types, required flags and enum values.  Nothing in this module invents
API fields; it only enforces what the registry declares.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class RegistryError(ValueError):
    """Registry file is missing or malformed."""


class SchemaError(ValueError):
    """Payload does not match the declared model schema."""


@dataclass(frozen=True)
class ParamSpec:
    key: str
    type: str
    required: bool
    default: Any = None
    options: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    max_length: int | None = None
    multiple: bool = False
    max_input_num: int | None = None
    accept: tuple[str, ...] = ()
    max_size_mb: int | None = None


@dataclass(frozen=True)
class ModelSpec:
    endpoint: str
    display_name: str
    output_type: str
    params: dict[str, ParamSpec]


def _param_from_json(raw: dict[str, Any]) -> ParamSpec:
    key = raw.get("fieldKey")
    if not key:
        raise RegistryError(f"param without fieldKey: {raw!r}")
    options = tuple(opt.get("value") for opt in raw.get("options") or ())
    accept = tuple(raw.get("accept") or ())
    return ParamSpec(
        key=key,
        type=str(raw.get("type", "")).upper(),
        required=bool(raw.get("required", False)),
        default=raw.get("defaultValue"),
        options=options,
        minimum=raw.get("min"),
        maximum=raw.get("max"),
        max_length=raw.get("maxLength"),
        multiple=bool(raw.get("multipleInputs", False)),
        max_input_num=raw.get("maxInputNum"),
        accept=accept,
        max_size_mb=raw.get("maxSize"),
    )


class ModelRegistry:
    """Loaded public model registry (endpoint -> schema)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RegistryError(f"model registry not found: {self.path}") from exc
        except json.JSONDecodeError as exc:
            raise RegistryError(f"invalid model registry JSON: {self.path}: {exc}") from exc

        self.version = str(data.get("version", "unknown"))
        self.models: dict[str, ModelSpec] = {}
        for raw in data.get("models") or ():
            endpoint = raw.get("endpoint")
            if not endpoint:
                continue
            params = {p.key: p for p in (_param_from_json(item) for item in raw.get("params") or ())}
            self.models[endpoint] = ModelSpec(
                endpoint=endpoint,
                display_name=str(raw.get("display_name") or raw.get("name_cn") or endpoint),
                output_type=str(raw.get("output_type") or ""),
                params=params,
            )

    def get(self, endpoint: str) -> ModelSpec:
        try:
            return self.models[endpoint]
        except KeyError as exc:
            raise SchemaError(
                f"endpoint not present in registry: {endpoint!r}. "
                "Do not guess endpoints; add/verify the schema first."
            ) from exc

    def validate(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and return a shallow copy of *payload*.

        Unknown fields are rejected so a typo cannot silently become a no-op.
        Optional fields with value ``None`` are dropped; empty strings are left
        to the caller (the contract recommends omitting them).
        """

        spec = self.get(endpoint)
        payload = {k: v for k, v in payload.items() if v is not None}

        unknown = sorted(set(payload) - set(spec.params))
        if unknown:
            raise SchemaError(f"{endpoint}: unknown parameter(s): {', '.join(unknown)}")

        missing = sorted(k for k, p in spec.params.items() if p.required and k not in payload)
        if missing:
            raise SchemaError(f"{endpoint}: missing required parameter(s): {', '.join(missing)}")

        for key, value in payload.items():
            self._validate_value(endpoint, spec.params[key], value)
        return dict(payload)

    def _validate_value(self, endpoint: str, spec: ParamSpec, value: Any) -> None:
        where = f"{endpoint}.{spec.key}"
        kind = spec.type

        if kind == "STRING":
            if not isinstance(value, str):
                raise SchemaError(f"{where}: expected str, got {type(value).__name__}")
            if spec.max_length is not None and len(value) > spec.max_length:
                raise SchemaError(f"{where}: length {len(value)} exceeds maxLength {spec.max_length}")
            return

        if kind == "INT":
            if not isinstance(value, int) or isinstance(value, bool):
                raise SchemaError(f"{where}: expected int, got {type(value).__name__}")
            self._check_range(where, spec, value)
            return

        if kind == "FLOAT":
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise SchemaError(f"{where}: expected number, got {type(value).__name__}")
            self._check_range(where, spec, value)
            return

        if kind == "BOOLEAN":
            if not isinstance(value, bool):
                raise SchemaError(
                    f"{where}: expected JSON boolean, got {type(value).__name__} "
                    "(do not send 'true'/'false' strings)"
                )
            return

        if kind == "LIST":
            if spec.options and value not in spec.options:
                raise SchemaError(f"{where}: {value!r} is not one of {list(spec.options)!r}")
            if not spec.options:
                raise SchemaError(f"{where}: registry has no enum options; refusing to guess")
            return

        if kind in {"IMAGE", "VIDEO", "AUDIO"}:
            if spec.multiple:
                if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
                    raise SchemaError(f"{where}: expected a list of URL strings")
                if spec.max_input_num is not None and len(value) > spec.max_input_num:
                    raise SchemaError(f"{where}: {len(value)} inputs exceeds maxInputNum {spec.max_input_num}")
                if not value:
                    raise SchemaError(f"{where}: input list must not be empty")
            elif not isinstance(value, str):
                raise SchemaError(f"{where}: expected a URL string")
            return

        if kind == "SIZE":
            if not isinstance(value, str):
                raise SchemaError(f"{where}: expected size string, got {type(value).__name__}")
            return

        raise SchemaError(f"{where}: unsupported registry type {kind!r}")

    @staticmethod
    def _check_range(where: str, spec: ParamSpec, value: float) -> None:
        if spec.minimum is not None and value < spec.minimum:
            raise SchemaError(f"{where}: {value} is below min {spec.minimum}")
        if spec.maximum is not None and value > spec.maximum:
            raise SchemaError(f"{where}: {value} is above max {spec.maximum}")
