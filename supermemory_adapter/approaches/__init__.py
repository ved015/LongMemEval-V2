"""Approach registry (plan section 9.2).

Each conversion approach lives in its own module inside this package and
registers itself with :func:`register_approach`. The registry records the
approach version and source hash so the run fingerprint pins the exact
conversion behavior. Unknown or duplicate names fail before any live
ingestion starts.

Concrete approach files self-register from this package. See
``docs/SUPERMEMORY.md`` for the authoring contract and supported scheduling
policies.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from pathlib import Path

from ..errors import ConfigurationError
from ..manifests import sha256_hex
from .base import (
    ApproachContext,
    DocumentPlan,
    DocumentSpec,
    RESERVED_METADATA_KEYS,
    TrajectoryConversionApproach,
)

__all__ = [
    "ApproachContext",
    "DocumentPlan",
    "DocumentSpec",
    "RESERVED_METADATA_KEYS",
    "TrajectoryConversionApproach",
    "register_approach",
    "get_approach",
    "available_approaches",
    "approach_source_hash",
    "discover_approaches",
]

_REGISTRY: dict[str, type[TrajectoryConversionApproach]] = {}
_DISCOVERED = False


def register_approach(
    approach_cls: type[TrajectoryConversionApproach],
) -> type[TrajectoryConversionApproach]:
    """Class decorator registering one approach under its unique name."""
    name = getattr(approach_cls, "name", "")
    version = getattr(approach_cls, "version", 0)
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError(
            f"Approach class {approach_cls.__qualname__} must set a non-empty name"
        )
    if not isinstance(version, int) or version < 1:
        raise ConfigurationError(
            f"Approach {name!r} must set an integer version >= 1"
        )
    existing = _REGISTRY.get(name)
    if existing is not None and existing is not approach_cls:
        raise ConfigurationError(
            f"Duplicate approach name {name!r}: "
            f"{existing.__module__} and {approach_cls.__module__}"
        )
    _REGISTRY[name] = approach_cls
    return approach_cls


def discover_approaches() -> None:
    """Import every module in this package so approaches self-register."""
    global _DISCOVERED
    if _DISCOVERED:
        return
    package_dir = Path(__file__).resolve().parent
    for module_info in pkgutil.iter_modules([str(package_dir)]):
        module_name = module_info.name
        if module_name.startswith("_") or module_name == "base":
            continue
        importlib.import_module(f"{__name__}.{module_name}")
    _DISCOVERED = True


def available_approaches() -> dict[str, type[TrajectoryConversionApproach]]:
    discover_approaches()
    return dict(_REGISTRY)


def get_approach(name: str) -> TrajectoryConversionApproach:
    discover_approaches()
    approach_cls = _REGISTRY.get(name)
    if approach_cls is None:
        raise ConfigurationError(
            f"Unknown approach {name!r}. Registered approaches: "
            f"{sorted(_REGISTRY) or '(none — add one under supermemory_adapter/approaches/)'}"
        )
    return approach_cls()


def approach_source_hash(name: str) -> str:
    """SHA-256 of the approach module and declared source dependencies."""
    discover_approaches()
    approach_cls = _REGISTRY.get(name)
    if approach_cls is None:
        raise ConfigurationError(f"Unknown approach {name!r}")
    module = inspect.getmodule(approach_cls)
    if module is None or not getattr(module, "__file__", None):
        raise ConfigurationError(
            f"Cannot locate source file for approach {name!r}"
        )
    module_names = (module.__name__, *approach_cls.source_dependency_modules)
    sources: list[bytes] = []
    for module_name in module_names:
        dependency = importlib.import_module(module_name)
        path = getattr(dependency, "__file__", None)
        if not path:
            raise ConfigurationError(
                f"Cannot locate source file for approach dependency {module_name!r}"
            )
        sources.extend((module_name.encode("utf-8"), b"\0", Path(path).read_bytes(), b"\0"))
    return sha256_hex(b"".join(sources))
