"""Unauthenticated, cache-backed OpenAI-compatible model discovery."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from ..config.settings import OpenAIEndpoint
from ..models.catalog import (
    OpenAIModelMetadata,
    OpenAIModelName,
    publish_openai_metadata,
)

_CACHE_VERSION = 1
_MAX_AGE = 24 * 60 * 60
_TIMEOUT = 3.0
_AMOUNT = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_LABEL = re.compile(r"[a-z][a-z0-9_]{0,63}")
_LOCK = threading.Lock()


def _positive(value):
    if value is not None and (type(value) is not int or not 0 < value <= 2**31 - 1):
        raise ValueError
    return value


def _labels(value):
    if value is None:
        return ()
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not _LABEL.fullmatch(item) for item in value
    ):
        raise ValueError
    return tuple(value)


def _price(value):
    if value is not None and (
        not isinstance(value, str) or len(value) > 64 or not _AMOUNT.fullmatch(value)
    ):
        raise ValueError
    return value


def _table(value, *, optional=False):
    if value is None and optional:
        return {}
    if not isinstance(value, dict):
        raise TypeError
    return value


def _metadata(record, *, dialect):
    if dialect == "generic":
        return OpenAIModelMetadata(input_modalities=())
    if dialect == "openrouter":
        architecture = _table(record.get("architecture"), optional=True)
        pricing = _table(record.get("pricing"), optional=True)
        top_provider = _table(record.get("top_provider"), optional=True)
        record = {
            "context_window": record.get("context_length"),
            "input_modalities": architecture.get("input_modalities"),
            "supported_parameters": record.get("supported_parameters"),
            "max_completion_tokens": top_provider.get("max_completion_tokens"),
            "input_price": pricing.get("prompt"),
            "output_price": pricing.get("completion"),
        }
    parameters = _labels(record.get("supported_parameters"))
    return OpenAIModelMetadata(
        context_window=_positive(record.get("context_window")),
        input_modalities=_labels(record.get("input_modalities")),
        tools="tools" in parameters,
        supported_parameters=parameters,
        max_completion_tokens=_positive(record.get("max_completion_tokens")),
        input_price=_price(record.get("input_price")),
        output_price=_price(record.get("output_price")),
    )


def _parse_models(payload, profile, dialect):
    models = _table(payload).get("data")
    if not isinstance(models, list):
        raise TypeError
    result = {}
    for model in models:
        record = _table(model)
        remote_id = record.get("id")
        if not isinstance(remote_id, str) or remote_id in result:
            raise ValueError
        OpenAIModelName(profile, remote_id)
        result[remote_id] = _metadata(record, dialect=dialect)
    return result


def _read_cache(path, profile, source, now):
    try:
        cache = _table(json.loads(path.read_bytes()))
        fetched = cache.get("fetched_at")
        if (
            type(cache.get("version")) is not int or cache["version"] != _CACHE_VERSION
            or cache.get("source") != source or type(fetched) not in (int, float)
            or not math.isfinite(fetched) or not 0 <= fetched <= now
        ):
            return None, False
        return _parse_models(cache, profile, "cache"), now - fetched < _MAX_AGE
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        return None, False


def _write_cache(path, source, now, models):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump({
                "version": _CACHE_VERSION,
                "fetched_at": now,
                "source": source,
                "data": [
                    {key: value for key, value in (("id", remote_id), *asdict(metadata).items()) if key != "stream_usage"}
                    for remote_id, metadata in models.items()
                ],
            }, handle)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _load_profile(home, profile, endpoint, client, now):
    path = home / "cache" / "openai-models" / f"{profile}.json"
    source = hashlib.sha256(f"{endpoint.catalog}:{endpoint.base_url}".encode()).hexdigest()
    cached, fresh = _read_cache(path, profile, source, now)
    if fresh:
        return cached
    params = None
    if endpoint.catalog == "openrouter":
        params = {"output_modalities": "text", "supported_parameters": "tools"}
    try:
        response = client.get(f"{endpoint.base_url}/models", params=params)
        response.raise_for_status()
        models = _parse_models(response.json(), profile, endpoint.catalog)
    except (httpx.HTTPError, ValueError, TypeError, RecursionError):
        return cached or {}
    try:
        _write_cache(path, source, now, models)
    except OSError:
        pass  # An unwritable cache must not discard successfully fetched metadata.
    return models


def refresh_openai_catalog(
    home: Path,
    endpoints: Mapping[str, OpenAIEndpoint],
    *,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, OpenAIModelMetadata]:
    """Refresh once per stale/missing profile, then publish the validated metadata.

    Call off the event loop. Profiles are global settings; no auth is used.
    """
    result = {}
    with _LOCK, httpx.Client(timeout=_TIMEOUT, trust_env=False, transport=transport) as client:
        now = time.time()
        for profile, endpoint in endpoints.items():
            models = _load_profile(home, profile, endpoint, client, now)
            for remote_id, override in endpoint.models.items():
                model = models.get(remote_id, OpenAIModelMetadata(input_modalities=()))
                models[remote_id] = replace(
                    model,
                    context_window=model.context_window or override.context_window,
                    input_modalities=model.input_modalities or override.input_modalities or (),
                    tools=model.tools or override.tools,
                    stream_usage=override.stream_usage,
                )
            for remote_id, model in models.items():
                result[str(OpenAIModelName(profile, remote_id))] = (
                    model if model.input_modalities else replace(model, input_modalities=("text",))
                )
        publish_openai_metadata(result)
    return result
