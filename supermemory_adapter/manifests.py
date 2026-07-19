"""Atomic JSON artifacts, canonical hashing, and secret redaction.

Plan sections 13.2 (atomic files), 17.1 (raw query artifacts), and 26
(secret handling). Every manifest is written to a temporary sibling file,
flushed, fsynced, and atomically renamed, so a partially written artifact is
never observed as complete.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECRET_KEY_PATTERN = re.compile(
    r"(authorization|api[_-]?key|apikey|secret|token|password|credential|signed[_-]?url)",
    re.IGNORECASE,
)

REDACTED_PLACEHOLDER = "<redacted>"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(payload: Any) -> str:
    """Serialize with stable key ordering for fingerprinting."""
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )


def sha256_hex(text: str | bytes) -> str:
    if isinstance(text, str):
        text = text.encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def stable_hash(payload: Any) -> str:
    """SHA-256 of the canonical JSON serialization of ``payload``."""
    return sha256_hex(canonical_json(payload))


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def redact(payload: Any) -> Any:
    """Recursively mask values whose keys look secret-bearing.

    Used before any request/response detail is persisted to an artifact or
    included in an exception. Keys are matched case-insensitively.
    """
    if isinstance(payload, dict):
        out: dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(key, str) and SECRET_KEY_PATTERN.search(key):
                out[key] = REDACTED_PLACEHOLDER
            else:
                out[key] = redact(value)
        return out
    if isinstance(payload, (list, tuple)):
        return [redact(item) for item in payload]
    return payload


def assert_no_secret_values(payload: Any, *, context: str) -> None:
    """Raise if a to-be-persisted payload contains a secret-looking key with a
    non-redacted value. This is a last-line safety net for saved configs."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if (
                isinstance(key, str)
                and SECRET_KEY_PATTERN.search(key)
                and isinstance(value, str)
                and value not in ("", REDACTED_PLACEHOLDER)
                # Environment *variable names* are fine; values are not.
                and not key.lower().endswith("_env")
            ):
                raise RuntimeError(
                    f"Refusing to persist secret-looking value under key {key!r} in {context}"
                )
            assert_no_secret_values(value, context=context)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            assert_no_secret_values(item, context=context)


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    """Write JSON via temp-file + fsync + atomic rename (plan 13.2)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=indent, ensure_ascii=True)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json(path: Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_json_or_none(path: Path) -> Any | None:
    try:
        return read_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
