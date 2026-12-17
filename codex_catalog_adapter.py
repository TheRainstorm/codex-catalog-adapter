#!/usr/bin/env python3
"""Expose provider model APIs as a local Codex ModelsResponse endpoint."""

from __future__ import annotations

import argparse
import base64
import copy
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

VERSION = "0.1.0"
PROVIDER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ALLOWED_FORMATS = {"auto", "openai", "opencode-v2", "codex"}
ALLOWED_SOURCE_TYPES = {"http", "command"}
ALLOWED_REASONING_LEVELS = {
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "ultra",
    "persistent",
}
REASONING_DESCRIPTIONS = {
    "none": "Disable configurable reasoning",
    "minimal": "Minimal reasoning for the fastest responses",
    "low": "Fast responses with lighter reasoning",
    "medium": "Balances speed and reasoning depth for everyday tasks",
    "high": "Greater reasoning depth for complex problems",
    "xhigh": "Extra high reasoning depth for complex problems",
    "max": "Maximum reasoning depth for the hardest problems",
    "ultra": "Maximum reasoning with automatic task delegation",
    "persistent": "Keep working on long-running tasks",
}
DEFAULT_INSTRUCTIONS = (
    "You are Codex, a coding agent. Follow the user's instructions carefully "
    "and use the provided tools."
)
DEFAULT_CONTEXT_WINDOW = 272000
MAX_SOURCE_BYTES = 32 * 1024 * 1024
DEFAULT_INCLUDE_TYPES = ("chat",)
DEFAULT_INCLUDE_STATUSES = ("active", "beta")
SOURCE_SHORTHAND_KEYS = (
    "type",
    "url",
    "command",
    "format",
    "cwd",
    "query",
    "headers",
    "headers_env",
    "forward_client_version",
    "timeout_seconds",
    "max_bytes",
)

LOGGER = logging.getLogger("codex_catalog_adapter")


class ConfigError(ValueError):
    """Raised when the adapter configuration is invalid."""


class SourceError(RuntimeError):
    """Raised when an upstream model source cannot be read or parsed."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_json_file(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {path}: {exc}") from exc


def _as_number(value: Any, name: str, *, minimum: float = 0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number")
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}")
    return float(value)


def _as_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer")
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}")
    return value


def _as_string_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ConfigError(f"{name} must be a list of strings")
    return list(value)


def _resolve_secret(spec: Mapping[str, Any], value_key: str, env_key: str, file_key: str) -> str:
    if value_key in spec:
        value = spec[value_key]
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{value_key} must be a non-empty string")
        return value
    if env_key in spec:
        env_name = spec[env_key]
        if not isinstance(env_name, str) or not env_name:
            raise ConfigError(f"{env_key} must name an environment variable")
        value = os.environ.get(env_name)
        if value is None or value == "":
            raise SourceError(f"environment variable {env_name} is not set")
        return value
    if file_key in spec:
        file_name = spec[file_key]
        if not isinstance(file_name, str) or not file_name:
            raise ConfigError(f"{file_key} must be a path")
        path = Path(os.path.expanduser(file_name))
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SourceError(f"cannot read credential file {path}: {exc}") from exc
        if not value:
            raise SourceError(f"credential file {path} is empty")
        return value
    raise ConfigError(f"one of {value_key}, {env_key}, {file_key} is required")


def build_source_headers(source: Mapping[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json", "User-Agent": f"codex-catalog-adapter/{VERSION}"}
    configured = source.get("headers", {})
    if configured:
        if not isinstance(configured, Mapping):
            raise ConfigError("source.headers must be an object")
        for name, value in configured.items():
            if not isinstance(name, str) or not isinstance(value, str):
                raise ConfigError("source.headers keys and values must be strings")
            headers[name] = value

    headers_env = source.get("headers_env", {})
    if headers_env:
        if not isinstance(headers_env, Mapping):
            raise ConfigError("source.headers_env must be an object")
        for name, env_name in headers_env.items():
            if not isinstance(name, str) or not isinstance(env_name, str):
                raise ConfigError("source.headers_env keys and values must be strings")
            value = os.environ.get(env_name)
            if value is None or value == "":
                raise SourceError(f"environment variable {env_name} is not set")
            headers[name] = value

    auth = source.get("auth", {"type": "none"})
    if not isinstance(auth, Mapping):
        raise ConfigError("source.auth must be an object")
    auth_type = auth.get("type", "none")
    if auth_type == "none":
        pass
    elif auth_type == "bearer":
        token = _resolve_secret(auth, "token", "token_env", "token_file")
        headers["Authorization"] = f"Bearer {token}"
    elif auth_type == "header":
        name = auth.get("name")
        if not isinstance(name, str) or not name:
            raise ConfigError("source.auth.name is required for header authentication")
        value = _resolve_secret(auth, "value", "value_env", "value_file")
        headers[name] = value
    elif auth_type == "basic":
        username = _resolve_secret(auth, "username", "username_env", "username_file")
        password = _resolve_secret(auth, "password", "password_env", "password_file")
        encoded = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {encoded}"
    else:
        raise ConfigError(f"unsupported source.auth.type: {auth_type}")

    for name, value in headers.items():
        if "\r" in name or "\n" in name or "\r" in value or "\n" in value:
            raise ConfigError("HTTP header names and values cannot contain newlines")
    return headers


@dataclass(frozen=True)
class SourceSpec:
    source_type: str
    source_format: str
    url: str | None
    command: tuple[str, ...] | None
    cwd: str | None
    auth: Mapping[str, Any]
    headers: Mapping[str, str]
    headers_env: Mapping[str, str]
    query: Mapping[str, str]
    forward_client_version: bool
    timeout_seconds: float
    provider_id_filter: str | None
    max_bytes: int


@dataclass(frozen=True)
class ProviderSpec:
    provider_id: str
    source: SourceSpec
    cache_ttl_seconds: float
    stale_if_error_seconds: float
    failure_backoff_seconds: float
    model_prefix: str
    strip_model_prefix: str
    rename_models: Mapping[str, str]
    include_models: frozenset[str]
    exclude_models: frozenset[str]
    include_regexes: tuple[re.Pattern[str], ...]
    exclude_regexes: tuple[re.Pattern[str], ...]
    include_statuses: frozenset[str] | None
    include_types: frozenset[str] | None
    require_tools: bool
    min_context_window: int | None
    sort_by: str
    priority_start: int
    defaults: Mapping[str, Any]
    model_overrides: Mapping[str, Mapping[str, Any]]
    metadata_catalog_file: str | None
    metadata_catalog_required: bool


@dataclass(frozen=True)
class AdapterConfig:
    host: str
    port: int
    providers: Mapping[str, ProviderSpec]
    max_source_bytes: int


def parse_source(
    provider_id: str,
    raw: Mapping[str, Any],
    global_max_bytes: int,
    default_timeout_seconds: float,
) -> SourceSpec:
    source_raw = raw.get("source")
    if source_raw is None:
        source = _source_from_provider_shorthand(provider_id, raw)
    elif not isinstance(source_raw, Mapping):
        raise ConfigError(f"providers.{provider_id}.source must be an object")
    else:
        source = source_raw
    source_type = source.get("type", "http")
    if source_type not in ALLOWED_SOURCE_TYPES:
        raise ConfigError(f"providers.{provider_id}.source.type must be http or command")
    source_format = source.get("format", "auto")
    if source_format not in ALLOWED_FORMATS:
        raise ConfigError(
            f"providers.{provider_id}.source.format must be one of {sorted(ALLOWED_FORMATS)}"
        )

    url = source.get("url")
    command = source.get("command")
    if source_type == "http":
        if not isinstance(url, str):
            raise ConfigError(f"providers.{provider_id}.source.url is required for HTTP sources")
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigError(f"providers.{provider_id}.source.url must be an absolute HTTP(S) URL")
        command_tuple = None
    else:
        if not isinstance(command, list) or not command or any(
            not isinstance(part, str) or not part for part in command
        ):
            raise ConfigError(f"providers.{provider_id}.source.command must be a non-empty string list")
        url = None
        command_tuple = tuple(command)

    cwd = source.get("cwd")
    if cwd is not None and not isinstance(cwd, str):
        raise ConfigError(f"providers.{provider_id}.source.cwd must be a string")
    query = source.get("query", {})
    if not isinstance(query, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in query.items()
    ):
        raise ConfigError(f"providers.{provider_id}.source.query must map strings to strings")
    headers = source.get("headers", {})
    headers_env = source.get("headers_env", {})
    if not isinstance(headers, Mapping) or not isinstance(headers_env, Mapping):
        raise ConfigError("source.headers and source.headers_env must be objects")
    auth = source.get("auth", {"type": "none"})
    if not isinstance(auth, Mapping):
        raise ConfigError(f"providers.{provider_id}.source.auth must be an object")
    forward = source.get("forward_client_version", True)
    if not isinstance(forward, bool):
        raise ConfigError(f"providers.{provider_id}.source.forward_client_version must be boolean")
    timeout = _as_number(
        source.get("timeout_seconds", default_timeout_seconds),
        f"providers.{provider_id}.source.timeout_seconds",
        minimum=0.1,
    )
    provider_filter = source.get("provider_id")
    if provider_filter is not None and not isinstance(provider_filter, str):
        raise ConfigError(f"providers.{provider_id}.source.provider_id must be a string")
    max_bytes = _as_int(
        source.get("max_bytes", global_max_bytes),
        f"providers.{provider_id}.source.max_bytes",
        minimum=1024,
    )
    return SourceSpec(
        source_type=source_type,
        source_format=source_format,
        url=url,
        command=command_tuple,
        cwd=cwd,
        auth=auth,
        headers=dict(headers),
        headers_env=dict(headers_env),
        query=dict(query),
        forward_client_version=forward,
        timeout_seconds=timeout,
        provider_id_filter=provider_filter,
        max_bytes=max_bytes,
    )


def _source_from_provider_shorthand(
    provider_id: str, raw: Mapping[str, Any]
) -> dict[str, Any]:
    source: dict[str, Any] = {}
    for key in SOURCE_SHORTHAND_KEYS:
        if key in raw:
            source[key] = raw[key]
    if "type" not in source and "command" in source and "url" not in source:
        source["type"] = "command"
    if "auth" in raw:
        source["auth"] = raw["auth"]
    else:
        for key in ("token", "token_env", "token_file"):
            if key in raw:
                source["auth"] = {"type": "bearer", key: raw[key]}
                break
    if "url" not in source and "command" not in source:
        raise ConfigError(
            f"providers.{provider_id}: provide source, url, or command"
        )
    return source


def parse_config(path: Path) -> AdapterConfig:
    return parse_config_dict(load_json_file(path))


def parse_config_dict(raw: Any) -> AdapterConfig:
    if not isinstance(raw, Mapping):
        raise ConfigError("top-level config must be an object")
    host = raw.get("listen_host", "127.0.0.1")
    if not isinstance(host, str) or not host:
        raise ConfigError("listen_host must be a non-empty string")
    port = _as_int(raw.get("listen_port", 3490), "listen_port", minimum=1)
    if port > 65535:
        raise ConfigError("listen_port must be <= 65535")
    max_source_bytes = _as_int(
        raw.get("max_source_bytes", MAX_SOURCE_BYTES), "max_source_bytes", minimum=1024
    )
    default_cache_ttl = _as_number(raw.get("cache_ttl_seconds", 60), "cache_ttl_seconds")
    default_stale = _as_number(
        raw.get("stale_if_error_seconds", 86400), "stale_if_error_seconds"
    )
    default_backoff = _as_number(
        raw.get("failure_backoff_seconds", 10), "failure_backoff_seconds"
    )
    default_timeout = _as_number(
        raw.get("request_timeout_seconds", 20), "request_timeout_seconds", minimum=0.1
    )

    raw_providers = raw.get("providers")
    if raw_providers is None and ("url" in raw or "command" in raw):
        provider_id = raw.get("provider_id", "default")
        if not isinstance(provider_id, str):
            raise ConfigError("provider_id must be a string")
        raw_providers = {provider_id: raw}
    if not isinstance(raw_providers, Mapping) or not raw_providers:
        raise ConfigError("providers must be a non-empty object")

    providers: dict[str, ProviderSpec] = {}
    for provider_id, provider_raw in raw_providers.items():
        if not isinstance(provider_id, str) or not PROVIDER_ID_RE.fullmatch(provider_id):
            raise ConfigError(f"invalid provider ID: {provider_id!r}")
        if not isinstance(provider_raw, Mapping):
            raise ConfigError(f"providers.{provider_id} must be an object")
        source = parse_source(provider_id, provider_raw, max_source_bytes, default_timeout)
        cache_ttl = _as_number(
            provider_raw.get("cache_ttl_seconds", default_cache_ttl),
            f"providers.{provider_id}.cache_ttl_seconds",
        )
        stale = _as_number(
            provider_raw.get("stale_if_error_seconds", default_stale),
            f"providers.{provider_id}.stale_if_error_seconds",
        )
        backoff = _as_number(
            provider_raw.get("failure_backoff_seconds", default_backoff),
            f"providers.{provider_id}.failure_backoff_seconds",
        )
        include_statuses_raw = provider_raw.get(
            "include_statuses", list(DEFAULT_INCLUDE_STATUSES)
        )
        include_statuses = None
        if include_statuses_raw is not None:
            include_statuses = frozenset(
                item.lower() for item in _as_string_list(include_statuses_raw, "include_statuses")
            )
        include_types_raw = provider_raw.get("include_types", list(DEFAULT_INCLUDE_TYPES))
        include_types = None
        if include_types_raw is not None:
            include_types = frozenset(
                item.lower() for item in _as_string_list(include_types_raw, "include_types")
            )
        rename_models = provider_raw.get("rename_models", {})
        if not isinstance(rename_models, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in rename_models.items()
        ):
            raise ConfigError(f"providers.{provider_id}.rename_models must map strings to strings")
        overrides = provider_raw.get("model_overrides", {})
        if not isinstance(overrides, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, Mapping)
            for key, value in overrides.items()
        ):
            raise ConfigError(f"providers.{provider_id}.model_overrides must map IDs to objects")
        defaults = provider_raw.get("defaults", {})
        if not isinstance(defaults, Mapping):
            raise ConfigError(f"providers.{provider_id}.defaults must be an object")
        include_regexes = tuple(
            re.compile(pattern)
            for pattern in _as_string_list(
                provider_raw.get("include_regex", []), f"providers.{provider_id}.include_regex"
            )
        )
        exclude_regexes = tuple(
            re.compile(pattern)
            for pattern in _as_string_list(
                provider_raw.get("exclude_regex", []), f"providers.{provider_id}.exclude_regex"
            )
        )
        min_context = provider_raw.get("min_context_window")
        if min_context is not None:
            min_context = _as_int(
                min_context, f"providers.{provider_id}.min_context_window", minimum=1
            )
        sort_by = provider_raw.get("sort_by", "source")
        if sort_by not in {"source", "id", "name"}:
            raise ConfigError(f"providers.{provider_id}.sort_by must be source, id, or name")
        require_tools = provider_raw.get("require_tools", False)
        if not isinstance(require_tools, bool):
            raise ConfigError(f"providers.{provider_id}.require_tools must be boolean")
        metadata_catalog_file = provider_raw.get("metadata_catalog_file")
        if metadata_catalog_file is not None and not isinstance(metadata_catalog_file, str):
            raise ConfigError(
                f"providers.{provider_id}.metadata_catalog_file must be a string"
            )
        metadata_catalog_required = provider_raw.get("metadata_catalog_required", False)
        if not isinstance(metadata_catalog_required, bool):
            raise ConfigError(
                f"providers.{provider_id}.metadata_catalog_required must be boolean"
            )
        providers[provider_id] = ProviderSpec(
            provider_id=provider_id,
            source=source,
            cache_ttl_seconds=cache_ttl,
            stale_if_error_seconds=stale,
            failure_backoff_seconds=backoff,
            model_prefix=str(provider_raw.get("model_prefix", "")),
            strip_model_prefix=str(provider_raw.get("strip_model_prefix", "")),
            rename_models=dict(rename_models),
            include_models=frozenset(
                _as_string_list(
                    provider_raw.get("include_models", []),
                    f"providers.{provider_id}.include_models",
                )
            ),
            exclude_models=frozenset(
                _as_string_list(
                    provider_raw.get("exclude_models", []),
                    f"providers.{provider_id}.exclude_models",
                )
            ),
            include_regexes=include_regexes,
            exclude_regexes=exclude_regexes,
            include_statuses=include_statuses,
            include_types=include_types,
            require_tools=require_tools,
            min_context_window=min_context,
            sort_by=sort_by,
            priority_start=_as_int(
                provider_raw.get("priority_start", 1),
                f"providers.{provider_id}.priority_start",
                minimum=1,
            ),
            defaults=dict(defaults),
            model_overrides=dict(overrides),
            metadata_catalog_file=metadata_catalog_file,
            metadata_catalog_required=metadata_catalog_required,
        )
    return AdapterConfig(
        host=host,
        port=port,
        providers=providers,
        max_source_bytes=max_source_bytes,
    )


def _first_value(mapping: Mapping[str, Any], paths: Sequence[Sequence[str]]) -> Any:
    for path in paths:
        current: Any = mapping
        for key in path:
            if not isinstance(current, Mapping) or key not in current:
                current = None
                break
            current = current[key]
        if current is not None:
            return current
    return None


def _extract_model_id(item: Mapping[str, Any]) -> str | None:
    for key in ("slug", "id", "modelID", "model"):
        value = item.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _extract_status(item: Mapping[str, Any]) -> str:
    value = item.get("status")
    if isinstance(value, str) and value:
        return value.lower()
    return "active"


def _extract_type(item: Mapping[str, Any]) -> str:
    value = item.get("type")
    if isinstance(value, str) and value:
        return value.lower()
    return "chat"


def _tools_supported(item: Mapping[str, Any]) -> bool | None:
    value = _first_value(
        item,
        (
            ("capabilities", "tools", "supported"),
            ("capabilities", "tools"),
            ("tool_call",),
            ("tools",),
        ),
    )
    if isinstance(value, bool):
        return value
    return None


def _reasoning_info(item: Mapping[str, Any]) -> tuple[list[dict[str, str]] | None, str | None, bool | None, bool | None]:
    existing = item.get("supported_reasoning_levels")
    upstream_default = item.get("default_reasoning_level")
    reasoning = _first_value(item, (("capabilities", "reasoning"), ("reasoning",)))
    supported: bool | None = None
    toggle: bool | None = None
    raw_levels: Any = None
    variants = item.get("variants")

    if isinstance(reasoning, bool):
        supported = reasoning
    elif isinstance(reasoning, Mapping):
        value = reasoning.get("supported")
        if isinstance(value, bool):
            supported = value
        value = reasoning.get("toggle")
        if isinstance(value, bool):
            toggle = value
        raw_levels = (
            reasoning.get("effort")
            or reasoning.get("efforts")
            or reasoning.get("levels")
            or reasoning.get("variants")
        )
        default = reasoning.get("default")
        if upstream_default is None and isinstance(default, Mapping):
            candidate = default.get("value")
            if isinstance(candidate, str):
                upstream_default = candidate

    if raw_levels is None and isinstance(variants, list):
        raw_levels = variants
    if raw_levels is None and isinstance(existing, list):
        raw_levels = existing

    normalized: list[dict[str, str]] = []
    if isinstance(raw_levels, list):
        seen: set[str] = set()
        for raw_level in raw_levels:
            description = ""
            if isinstance(raw_level, Mapping):
                effort = raw_level.get("effort") or raw_level.get("id") or raw_level.get("name")
                raw_description = raw_level.get("description")
                if isinstance(raw_description, str):
                    description = raw_description
            else:
                effort = raw_level
            if not isinstance(effort, str):
                continue
            effort = effort.strip().lower()
            effort = {"thinking": "high", "off": "none", "default": "medium"}.get(effort, effort)
            if effort not in ALLOWED_REASONING_LEVELS or effort in seen:
                continue
            seen.add(effort)
            normalized.append(
                {
                    "effort": effort,
                    "description": description or REASONING_DESCRIPTIONS.get(effort, ""),
                }
            )
    return normalized or None, upstream_default if isinstance(upstream_default, str) else None, supported, toggle


def _normalize_reasoning(
    item: Mapping[str, Any], defaults: Mapping[str, Any]
) -> tuple[list[dict[str, str]], str]:
    fallback_raw = defaults.get("reasoning_levels")
    if fallback_raw is None:
        fallback_raw = ["low", "medium", "high"]
    if not isinstance(fallback_raw, list):
        raise ConfigError("defaults.reasoning_levels must be a list")
    fallback: list[dict[str, str]] = []
    for raw_level in fallback_raw:
        if not isinstance(raw_level, str):
            raise ConfigError("defaults.reasoning_levels entries must be strings")
        effort = raw_level.lower()
        if effort not in ALLOWED_REASONING_LEVELS:
            raise ConfigError(f"unsupported defaults.reasoning_levels entry: {raw_level}")
        fallback.append(
            {"effort": effort, "description": REASONING_DESCRIPTIONS.get(effort, "")}
        )

    levels, upstream_default, supported, toggle = _reasoning_info(item)
    if levels:
        chosen_levels = levels
    elif supported is False:
        chosen_levels = [{"effort": "none", "description": REASONING_DESCRIPTIONS["none"]}]
    elif toggle:
        chosen_levels = [
            {"effort": "none", "description": REASONING_DESCRIPTIONS["none"]},
            {"effort": "high", "description": REASONING_DESCRIPTIONS["high"]},
        ]
    else:
        chosen_levels = fallback

    available = [entry["effort"] for entry in chosen_levels]
    wanted_defaults = [
        upstream_default,
        defaults.get("default_reasoning_level"),
        "high",
        "max",
        "medium",
        "low",
        "none",
    ]
    chosen_default = available[0]
    for candidate in wanted_defaults:
        if isinstance(candidate, str) and candidate in available:
            chosen_default = candidate
            break
    return chosen_levels, chosen_default


def _normalize_modalities(item: Mapping[str, Any], defaults: Mapping[str, Any]) -> list[str]:
    raw = _first_value(
        item,
        (
            ("input_modalities",),
            ("modalities", "input"),
            ("capabilities", "input"),
            ("architecture", "input_modalities"),
        ),
    )
    values: list[Any]
    if raw is None:
        values = list(defaults.get("input_modalities", ["text"]))
    elif isinstance(raw, list):
        values = raw
    else:
        values = [raw]

    result: list[str] = []
    for value in values:
        if not isinstance(value, str):
            continue
        lowered = value.lower()
        if lowered == "text" or lowered.startswith("text/"):
            modality = "text"
        elif lowered == "image" or lowered.startswith("image/"):
            modality = "image"
        elif lowered == "audio" or lowered.startswith("audio/"):
            modality = "audio"
        else:
            continue
        if modality not in result:
            result.append(modality)
    if "text" not in result and defaults.get("add_text_modality", True):
        result.insert(0, "text")
    return result or ["text"]


def _extract_context(item: Mapping[str, Any], defaults: Mapping[str, Any]) -> tuple[int, int]:
    context_raw = _first_value(
        item,
        (
            ("limit", "context"),
            ("context_window",),
            ("max_context_window",),
            ("context_length",),
            ("model_context_window",),
        ),
    )
    fallback = defaults.get("context_window", DEFAULT_CONTEXT_WINDOW)
    if isinstance(fallback, bool) or not isinstance(fallback, int) or fallback <= 0:
        raise ConfigError("defaults.context_window must be a positive integer")
    if isinstance(context_raw, bool) or not isinstance(context_raw, int) or context_raw <= 0:
        context = fallback
    else:
        context = context_raw
    max_raw = _first_value(item, (("max_context_window",), ("max_context_tokens",)))
    if isinstance(max_raw, bool) or not isinstance(max_raw, int) or max_raw <= 0:
        max_context = context
    else:
        max_context = max(max_raw, context)
    return context, max_context


def _transform_model_id(
    raw_id: str, spec: ProviderSpec
) -> str:
    model_id = raw_id
    if spec.strip_model_prefix and model_id.startswith(spec.strip_model_prefix):
        model_id = model_id[len(spec.strip_model_prefix) :]
    model_id = spec.rename_models.get(model_id, spec.rename_models.get(raw_id, model_id))
    if spec.model_prefix:
        model_id = f"{spec.model_prefix}{model_id}"
    return model_id


def _filter_model(raw_id: str, model_id: str, spec: ProviderSpec, item: Mapping[str, Any], context: int) -> bool:
    if spec.include_models and raw_id not in spec.include_models and model_id not in spec.include_models:
        return False
    if raw_id in spec.exclude_models or model_id in spec.exclude_models:
        return False
    if spec.include_regexes and not any(
        pattern.search(model_id) or pattern.search(raw_id) for pattern in spec.include_regexes
    ):
        return False
    if any(pattern.search(model_id) or pattern.search(raw_id) for pattern in spec.exclude_regexes):
        return False
    if spec.include_statuses is not None and _extract_status(item) not in spec.include_statuses:
        return False
    if spec.include_types is not None and _extract_type(item) not in spec.include_types:
        return False
    if spec.require_tools and _tools_supported(item) is not True:
        return False
    if spec.min_context_window is not None and context < spec.min_context_window:
        return False
    return True


def _display_name(item: Mapping[str, Any], model_id: str) -> str:
    for key in ("display_name", "name", "title"):
        value = item.get(key)
        if isinstance(value, str) and value:
            return value
    return model_id


def _description(item: Mapping[str, Any], provider_id: str, display_name: str) -> str:
    value = item.get("description")
    if isinstance(value, str) and value:
        return value
    return f"{display_name} via {provider_id}"


def _load_metadata_catalog(spec: ProviderSpec) -> dict[str, Mapping[str, Any]]:
    if not spec.metadata_catalog_file:
        return {}
    path = Path(os.path.expanduser(spec.metadata_catalog_file))
    if not path.exists():
        message = f"metadata catalog does not exist: {path}"
        if spec.metadata_catalog_required:
            raise SourceError(message)
        LOGGER.warning("%s: %s", spec.provider_id, message)
        return {}
    try:
        data = load_json_file(path)
    except ConfigError as exc:
        raise SourceError(str(exc)) from exc
    if not isinstance(data, Mapping) or not isinstance(data.get("models"), list):
        raise SourceError(f"metadata catalog {path} must contain a models array")
    result: dict[str, Mapping[str, Any]] = {}
    for model in data["models"]:
        if not isinstance(model, Mapping):
            continue
        slug = model.get("slug")
        if not isinstance(slug, str) or not slug:
            continue
        if slug in result:
            raise SourceError(f"metadata catalog {path} contains duplicate slug: {slug}")
        result[slug] = model
    return result


def _explicit_context(item: Mapping[str, Any]) -> bool:
    value = _first_value(
        item,
        (
            ("limit", "context"),
            ("context_window",),
            ("max_context_window",),
            ("context_length",),
            ("model_context_window",),
        ),
    )
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _explicit_modalities(item: Mapping[str, Any]) -> bool:
    return _first_value(
        item,
        (
            ("input_modalities",),
            ("modalities", "input"),
            ("capabilities", "input"),
            ("architecture", "input_modalities"),
        ),
    ) is not None


def _has_explicit_reasoning(item: Mapping[str, Any]) -> bool:
    levels, _, _, _ = _reasoning_info(item)
    return bool(levels)


def _has_explicit_name(item: Mapping[str, Any]) -> bool:
    return any(
        isinstance(item.get(key), str) and item.get(key)
        for key in ("display_name", "name", "title")
    )


def _build_generated_model(
    item: Mapping[str, Any],
    model_id: str,
    spec: ProviderSpec,
    priority: int,
    template_model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    defaults = spec.defaults
    reasoning_levels, default_reasoning = _normalize_reasoning(item, defaults)
    modalities = _normalize_modalities(item, defaults)
    context, max_context = _extract_context(item, defaults)
    tools = _tools_supported(item)
    supports_parallel = bool(defaults.get("supports_parallel_tool_calls", True))
    if tools is False:
        supports_parallel = False

    effective_percent = defaults.get("effective_context_window_percent", 100)
    if isinstance(effective_percent, bool) or not isinstance(effective_percent, int):
        raise ConfigError("defaults.effective_context_window_percent must be an integer")
    if not 1 <= effective_percent <= 100:
        raise ConfigError("defaults.effective_context_window_percent must be between 1 and 100")
    compact_ratio = defaults.get("auto_compact_ratio", 0.9)
    if isinstance(compact_ratio, bool) or not isinstance(compact_ratio, (int, float)):
        raise ConfigError("defaults.auto_compact_ratio must be a number")
    if not 0 < compact_ratio < 1:
        raise ConfigError("defaults.auto_compact_ratio must be between 0 and 1")
    truncation_limit = defaults.get("truncation_limit", 10000)
    if isinstance(truncation_limit, bool) or not isinstance(truncation_limit, int) or truncation_limit <= 0:
        raise ConfigError("defaults.truncation_limit must be a positive integer")

    display_name = _display_name(item, model_id)
    base_fields = defaults.get("model_fields", {})
    if not isinstance(base_fields, Mapping):
        raise ConfigError("defaults.model_fields must be an object")
    model = copy.deepcopy(dict(base_fields))
    model.update(
        {
            "slug": model_id,
            "display_name": display_name,
            "description": _description(item, spec.provider_id, display_name),
            "default_reasoning_level": default_reasoning,
            "supported_reasoning_levels": reasoning_levels,
            "shell_type": defaults.get("shell_type", "shell_command"),
            "visibility": "list",
            "supported_in_api": True,
            "priority": priority,
            "additional_speed_tiers": [],
            "service_tiers": [],
            "availability_nux": None,
            "upgrade": None,
            "model_messages": {
                "instructions_template": defaults.get(
                    "instructions_template", DEFAULT_INSTRUCTIONS
                )
            },
            "support_verbosity": False,
            "truncation_policy": {"mode": "tokens", "limit": truncation_limit},
            "supports_parallel_tool_calls": supports_parallel,
            "experimental_supported_tools": [],
            "context_window": context,
            "max_context_window": max_context,
            "effective_context_window_percent": effective_percent,
            "auto_compact_token_limit": max(1, int(context * compact_ratio)),
            "input_modalities": modalities,
            "supports_image_detail_original": "image" in modalities,
        }
    )
    if template_model:
        model = deep_merge(model, template_model)
        model["slug"] = model_id
        if _has_explicit_name(item):
            model["display_name"] = display_name
        if isinstance(item.get("description"), str) and item.get("description"):
            model["description"] = item["description"]
        if _explicit_context(item):
            model["context_window"] = context
            model["max_context_window"] = max_context
            model["auto_compact_token_limit"] = max(1, int(context * compact_ratio))
        if _has_explicit_reasoning(item):
            model["supported_reasoning_levels"] = reasoning_levels
            model["default_reasoning_level"] = default_reasoning
        if _explicit_modalities(item):
            model["input_modalities"] = modalities
            model["supports_image_detail_original"] = "image" in modalities
        if _tools_supported(item) is not None:
            model["supports_parallel_tool_calls"] = supports_parallel
        model["priority"] = priority
    return model


def _apply_model_override(
    model: dict[str, Any], override: Mapping[str, Any], defaults: Mapping[str, Any]
) -> dict[str, Any]:
    merged = deep_merge(model, override)
    if "context_window" in override:
        context = merged.get("context_window")
        if isinstance(context, bool) or not isinstance(context, int) or context <= 0:
            raise ConfigError("model override context_window must be a positive integer")
        if "max_context_window" not in override:
            merged["max_context_window"] = context
        if "auto_compact_token_limit" not in override:
            ratio = defaults.get("auto_compact_ratio", 0.8)
            merged["auto_compact_token_limit"] = max(1, int(context * ratio))
    return merged


def extract_catalog_items(payload: Any, source_format: str) -> tuple[list[Mapping[str, Any]], str]:
    detected = source_format
    if source_format == "auto":
        if isinstance(payload, Mapping) and isinstance(payload.get("models"), list):
            detected = "codex"
        elif isinstance(payload, Mapping) and isinstance(payload.get("data"), list):
            detected = "opencode-v2"
            data = payload["data"]
            if not any(isinstance(item, Mapping) and item.get("providerID") for item in data):
                detected = "openai"
        elif isinstance(payload, list):
            detected = "openai"
        else:
            raise SourceError("cannot auto-detect source format")

    if detected == "codex":
        if not isinstance(payload, Mapping) or not isinstance(payload.get("models"), list):
            raise SourceError("Codex source must contain a top-level models array")
        items = payload["models"]
    elif detected in {"openai", "opencode-v2"}:
        if isinstance(payload, Mapping):
            items = payload.get("data")
            if items is None:
                items = payload.get("models")
        else:
            items = payload
        if not isinstance(items, list):
            raise SourceError("OpenAI/OpenCode source must contain an array")
    else:
        raise SourceError(f"unsupported source format: {detected}")
    if any(not isinstance(item, Mapping) for item in items):
        raise SourceError("every model entry must be an object")
    return list(items), detected


def transform_catalog(
    payload: Any,
    spec: ProviderSpec,
    metadata_catalog: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    items, detected_format = extract_catalog_items(payload, spec.source.source_format)
    transformed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        provider_id = item.get("providerID")
        if spec.source.provider_id_filter and provider_id != spec.source.provider_id_filter:
            continue
        raw_id = _extract_model_id(item)
        if raw_id is None:
            LOGGER.warning("%s: skipping model without an ID", spec.provider_id)
            continue
        model_id = _transform_model_id(raw_id, spec)
        if not model_id:
            LOGGER.warning("%s: skipping model %s with an empty transformed ID", spec.provider_id, raw_id)
            continue
        context, _ = _extract_context(item, spec.defaults)
        if not _filter_model(raw_id, model_id, spec, item, context):
            continue
        template_model = None
        if metadata_catalog:
            template_model = metadata_catalog.get(model_id) or metadata_catalog.get(raw_id)
        generated = _build_generated_model(
            item,
            model_id,
            spec,
            spec.priority_start + len(transformed),
            template_model=template_model,
        )
        if detected_format == "codex":
            generated = deep_merge(generated, item)
            generated["slug"] = model_id
            if not isinstance(generated.get("display_name"), str) or not generated.get("display_name"):
                generated["display_name"] = _display_name(item, model_id)
        override = spec.model_overrides.get(model_id) or spec.model_overrides.get(raw_id)
        if override:
            generated = _apply_model_override(generated, override, spec.defaults)
        if generated["slug"] in seen:
            raise SourceError(f"duplicate transformed model ID: {generated['slug']}")
        seen.add(generated["slug"])
        transformed.append(generated)

    if spec.sort_by == "id":
        transformed.sort(key=lambda model: str(model.get("slug", "")))
    elif spec.sort_by == "name":
        transformed.sort(key=lambda model: str(model.get("display_name", "")).casefold())
    if transformed:
        for priority, model in enumerate(transformed, start=spec.priority_start):
            model["priority"] = priority
    if not transformed:
        raise SourceError("source produced no usable models")
    return {"models": transformed}


def fetch_payload(spec: ProviderSpec, client_version: str | None) -> Any:
    source = spec.source
    if source.source_type == "http":
        assert source.url is not None
        parsed = urlsplit(source.url)
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        if source.forward_client_version and client_version:
            query["client_version"] = client_version
        query.update(source.query)
        url = urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment)
        )
        headers = build_source_headers(
            {
                "auth": source.auth,
                "headers": source.headers,
                "headers_env": source.headers_env,
            }
        )
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=source.timeout_seconds) as response:
                content_type = response.headers.get("Content-Type", "")
                raw = response.read(source.max_bytes + 1)
        except urllib.error.HTTPError as exc:
            body = exc.read(500).decode("utf-8", "replace")
            raise SourceError(f"upstream HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SourceError(f"upstream request failed: {exc}") from exc
        if len(raw) > source.max_bytes:
            raise SourceError(f"upstream response exceeds {source.max_bytes} bytes")
        if content_type and "json" not in content_type.lower():
            raise SourceError(f"upstream returned unexpected content type: {content_type}")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SourceError(f"upstream returned invalid JSON: {exc}") from exc

    assert source.command is not None
    env = os.environ.copy()
    if client_version:
        env["CODEX_CATALOG_CLIENT_VERSION"] = client_version
    try:
        completed = subprocess.run(
            source.command,
            cwd=source.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=source.timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SourceError(f"source command failed: {exc}") from exc
    if completed.returncode != 0:
        stderr = completed.stderr[:500].decode("utf-8", "replace")
        raise SourceError(f"source command exited {completed.returncode}: {stderr}")
    if len(completed.stdout) > source.max_bytes:
        raise SourceError(f"source command output exceeds {source.max_bytes} bytes")
    try:
        return json.loads(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SourceError(f"source command returned invalid JSON: {exc}") from exc


@dataclass
class CacheEntry:
    catalog: dict[str, Any]
    fetched_monotonic: float
    fetched_at: str
    client_version: str | None


class ProviderRuntime:
    def __init__(self, spec: ProviderSpec):
        self.spec = spec
        self._lock = threading.Lock()
        self._cache: CacheEntry | None = None
        self._last_attempt_monotonic = 0.0
        self._last_error: str | None = None
        self._last_error_at: str | None = None

    def get(self, client_version: str | None, *, force: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if self._cache and not force:
                age = now - self._cache.fetched_monotonic
                if age <= self.spec.cache_ttl_seconds:
                    return self._cache.catalog, self._metadata(stale=False)
                if (
                    self._last_error
                    and now - self._last_attempt_monotonic < self.spec.failure_backoff_seconds
                    and self.spec.stale_if_error_seconds > 0
                    and age <= self.spec.stale_if_error_seconds
                ):
                    return self._cache.catalog, self._metadata(stale=True)

            try:
                payload = fetch_payload(self.spec, client_version)
                metadata_catalog = _load_metadata_catalog(self.spec)
                catalog = transform_catalog(payload, self.spec, metadata_catalog)
            except Exception as exc:
                self._last_attempt_monotonic = time.monotonic()
                self._last_error = str(exc)
                self._last_error_at = utc_now_iso()
                if (
                    self._cache
                    and self.spec.stale_if_error_seconds > 0
                    and time.monotonic() - self._cache.fetched_monotonic
                    <= self.spec.stale_if_error_seconds
                ):
                    LOGGER.warning(
                        "%s: refresh failed, serving cached catalog: %s",
                        self.spec.provider_id,
                        exc,
                    )
                    return self._cache.catalog, self._metadata(stale=True)
                raise

            self._last_attempt_monotonic = time.monotonic()
            self._last_error = None
            self._last_error_at = None
            self._cache = CacheEntry(
                catalog=catalog,
                fetched_monotonic=time.monotonic(),
                fetched_at=utc_now_iso(),
                client_version=client_version,
            )
            LOGGER.info(
                "%s: refreshed %d models", self.spec.provider_id, len(catalog["models"])
            )
            return catalog, self._metadata(stale=False)

    def status(self) -> dict[str, Any]:
        with self._lock:
            if not self._cache:
                result = {"cached": False}
            else:
                result = {
                    "cached": True,
                    "model_count": len(self._cache.catalog["models"]),
                    "fetched_at": self._cache.fetched_at,
                    "age_seconds": round(time.monotonic() - self._cache.fetched_monotonic, 3),
                }
            result.update(
                {
                    "last_error": self._last_error,
                    "last_error_at": self._last_error_at,
                    "source_type": self.spec.source.source_type,
                    "source_format": self.spec.source.source_format,
                }
            )
            return result

    def _metadata(self, *, stale: bool) -> dict[str, Any]:
        if not self._cache:
            return {"stale": stale}
        return {
            "stale": stale,
            "fetched_at": self._cache.fetched_at,
            "model_count": len(self._cache.catalog["models"]),
            "last_error": self._last_error,
        }


class CatalogService:
    def __init__(self, config: AdapterConfig):
        self.config = config
        self.runtimes = {
            provider_id: ProviderRuntime(spec)
            for provider_id, spec in config.providers.items()
        }

    def get_catalog(
        self, provider_id: str, client_version: str | None, *, force: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        runtime = self.runtimes.get(provider_id)
        if runtime is None:
            raise KeyError(provider_id)
        return runtime.get(client_version, force=force)

    def health(self) -> dict[str, Any]:
        providers = {
            provider_id: runtime.status()
            for provider_id, runtime in self.runtimes.items()
        }
        failed = any(provider.get("last_error") for provider in providers.values())
        return {
            "status": "degraded" if failed else "ok",
            "version": VERSION,
            "checked_at": utc_now_iso(),
            "providers": providers,
        }

    def check_all(self) -> tuple[dict[str, Any], bool]:
        results: dict[str, Any] = {}
        success = True
        for provider_id, runtime in self.runtimes.items():
            try:
                catalog, metadata = runtime.get(None, force=True)
                results[provider_id] = {
                    "ok": True,
                    "model_count": len(catalog["models"]),
                    "first_model": catalog["models"][0]["slug"],
                    "metadata": metadata,
                }
            except Exception as exc:
                success = False
                results[provider_id] = {"ok": False, "error": str(exc)}
        return {"version": VERSION, "checked_at": utc_now_iso(), "providers": results}, success


class AdapterHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class RequestHandler(BaseHTTPRequestHandler):
    server_version = f"codex-catalog-adapter/{VERSION}"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._handle_get(head=False)

    def do_HEAD(self) -> None:
        self._handle_get(head=True)

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        match = re.fullmatch(r"/v1/([^/]+)/refresh/?", parsed.path)
        if not match:
            self._send_error(404, "not_found", "unknown route")
            return
        provider_id = unquote(match.group(1))
        try:
            _, metadata = self.server.catalog_service.get_catalog(provider_id, None, force=True)
        except KeyError:
            self._send_error(404, "provider_not_found", f"unknown provider: {provider_id}")
            return
        except Exception as exc:
            self._send_error(502, "refresh_failed", str(exc))
            return
        self._send_json({"refreshed": True, "provider": provider_id, **metadata})

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Allow", "GET, HEAD, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _handle_get(self, *, head: bool) -> None:
        parsed = urlsplit(self.path)
        if parsed.path in {"/healthz", "/health"}:
            self._send_json(self.server.catalog_service.health(), head=head)
            return
        if parsed.path in {"/v1/providers", "/providers"}:
            providers = list(self.server.catalog_service.runtimes)
            self._send_json({"providers": providers}, head=head)
            return

        match = (
            re.fullmatch(r"/v1/([^/]+)/codex/models/?", parsed.path)
            or re.fullmatch(r"/codex/([^/]+)/models/?", parsed.path)
            or re.fullmatch(r"/([^/]+)/codex/models/?", parsed.path)
        )
        if not match:
            self._send_error(404, "not_found", "unknown route", head=head)
            return
        provider_id = unquote(match.group(1))
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        client_version = query.get("client_version")
        force = query.get("refresh") in {"1", "true", "yes"}
        try:
            catalog, metadata = self.server.catalog_service.get_catalog(
                provider_id, client_version, force=force
            )
        except KeyError:
            self._send_error(404, "provider_not_found", f"unknown provider: {provider_id}", head=head)
            return
        except Exception as exc:
            self._send_error(502, "catalog_unavailable", str(exc), head=head)
            return
        self._send_json(
            catalog,
            head=head,
            headers={
                "X-Codex-Catalog-Provider": provider_id,
                "X-Codex-Catalog-Fetched-At": str(metadata.get("fetched_at", "")),
                "X-Codex-Catalog-Stale": "true" if metadata.get("stale") else "false",
            },
        )

    def _send_error(self, status: int, code: str, message: str, *, head: bool = False) -> None:
        self._send_json(
            {"error": {"code": code, "message": message}},
            status=status,
            head=head,
        )

    def _send_json(
        self,
        payload: Any,
        *,
        status: int = 200,
        head: bool = False,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if headers:
            for name, value in headers.items():
                self.send_header(name, value)
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.debug("%s - %s", self.address_string(), fmt % args)


def serve(config: AdapterConfig, *, host: str | None = None, port: int | None = None) -> int:
    service = CatalogService(config)
    server = AdapterHTTPServer((host or config.host, port or config.port), RequestHandler)
    server.catalog_service = service
    bind_host, bind_port = server.server_address[:2]
    LOGGER.info("listening on http://%s:%s", bind_host, bind_port)
    for provider_id, spec in config.providers.items():
        LOGGER.info(
            "provider %s: %s %s format=%s",
            provider_id,
            spec.source.source_type,
            spec.source.url or " ".join(spec.source.command or ()),
            spec.source.source_format,
        )

    def stop_server(signum: int, _frame: Any) -> None:
        LOGGER.info("received signal %s, stopping", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
    return 0


def default_config_path() -> Path:
    return Path.home() / ".config" / "codex-catalog-adapter" / "config.json"


def build_inline_config(args: argparse.Namespace) -> AdapterConfig:
    provider: dict[str, Any] = {"url": args.source_url}
    if args.token is not None:
        provider["token"] = args.token
    elif args.token_env is not None:
        provider["token_env"] = args.token_env
    if args.source_format is not None:
        provider["format"] = args.source_format
    return parse_config_dict({"providers": {args.provider_id or "default": provider}})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"path to JSON configuration (default: {default_config_path()})",
    )
    parser.add_argument(
        "--url",
        "--source-url",
        dest="source_url",
        help="upstream model list URL; skips --config and uses built-in defaults",
    )
    token_group = parser.add_mutually_exclusive_group()
    token_group.add_argument("--token", help="bearer token for --url (visible in process list)")
    token_group.add_argument("--token-env", help="env var holding the bearer token for --url")
    parser.add_argument("--provider-id", help="provider ID for --url (default: default)")
    parser.add_argument(
        "--format",
        dest="source_format",
        choices=sorted(ALLOWED_FORMATS),
        help="source format for --url (default: auto)",
    )
    parser.add_argument("--host", help="override listen_host")
    parser.add_argument("--port", type=int, help="override listen_port")
    parser.add_argument("--check", action="store_true", help="fetch and validate every provider")
    parser.add_argument("--print-provider", help="print one provider catalog and exit")
    parser.add_argument(
        "--export",
        nargs="?",
        const="all",
        metavar="PROVIDER|PATH",
        help=(
            "write a catalog to a file and exit: a provider ID writes to --export-path "
            "(default codex-catalog-<id>.json), 'all' writes every provider to --export-path "
            "(default codex-catalogs.json), any other value is treated as the output path"
        ),
    )
    parser.add_argument("--export-path", help="output file for --export")
    parser.add_argument("--verbose", action="store_true", help="enable debug logging")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    inline_options_used = any(
        value is not None
        for value in (args.token, args.token_env, args.provider_id, args.source_format)
    )
    if args.source_url is not None:
        if args.config is not None:
            LOGGER.error("--url/--source-url cannot be combined with --config")
            return 2
        try:
            config = build_inline_config(args)
        except ConfigError as exc:
            LOGGER.error("configuration error: %s", exc)
            return 2
    else:
        if inline_options_used:
            LOGGER.error(
                "--token, --token-env, --provider-id, and --format require --url/--source-url"
            )
            return 2
        try:
            config = parse_config((args.config or default_config_path()).expanduser())
        except ConfigError as exc:
            LOGGER.error("configuration error: %s", exc)
            return 2

    if args.check:
        service = CatalogService(config)
        result, success = service.check_all()
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0 if success else 2

    if args.print_provider:
        service = CatalogService(config)
        try:
            catalog, _ = service.get_catalog(args.print_provider, None, force=True)
        except Exception as exc:
            LOGGER.error("cannot print provider %s: %s", args.print_provider, exc)
            return 2
        json.dump(catalog, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0

    if args.export is not None:
        service = CatalogService(config)
        export_path = Path(args.export_path).expanduser() if args.export_path else None
        if args.export == "all":
            target = export_path or Path("codex-catalogs.json")
            try:
                payload = {pid: service.get_catalog(pid, None, force=True)[0] for pid in config.providers}
            except Exception as exc:
                LOGGER.error("cannot export catalogs: %s", exc)
                return 2
        else:
            if args.export in config.providers:
                provider_id = args.export
                target = export_path or Path(f"codex-catalog-{provider_id}.json")
            elif len(config.providers) == 1:
                if export_path is not None:
                    LOGGER.error("--export PATH cannot be combined with --export-path")
                    return 2
                provider_id = next(iter(config.providers))
                target = Path(args.export).expanduser()
            else:
                LOGGER.error(
                    "unknown provider %s; valid providers: %s",
                    args.export,
                    ", ".join(config.providers),
                )
                return 2
            try:
                payload = service.get_catalog(provider_id, None, force=True)[0]
            except Exception as exc:
                LOGGER.error("cannot export provider %s: %s", provider_id, exc)
                return 2
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {target}")
        return 0

    try:
        return serve(config, host=args.host, port=args.port)
    except OSError as exc:
        LOGGER.error("cannot start server: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
