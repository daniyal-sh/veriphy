"""Canonical JSON serialization and SHA-256 content addressing.

Every proof certificate, DAG node, and ledger artifact is hashed via its
canonical JSON form so independent checkers (Python now, Rust later) agree
byte-for-byte on content hashes.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any


def normalize_for_json(obj: Any) -> Any:
    """Recursively normalize Python values into strict JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            raise ValueError(f"Non-finite float not permitted in canonical JSON: {obj!r}")
        return obj
    if isinstance(obj, Fraction):
        return {"__rat__": f"{obj.numerator}/{obj.denominator}"}
    if isinstance(obj, (list, tuple)):
        return [normalize_for_json(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): normalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if hasattr(obj, "to_dict"):
        return normalize_for_json(obj.to_dict())
    raise TypeError(f"Unsupported type for canonical serialization: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Serialize an object to deterministic compact UTF-8 JSON."""
    normalized = normalize_for_json(obj)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_hash(obj: Any) -> str:
    """Compute SHA-256 hex digest of an object's canonical JSON serialization."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_fraction(val: Any) -> Fraction:
    """Parse an exact rational from canonical JSON representation or int/str."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, bool):
        raise TypeError("Bool is not a rational number")
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        return Fraction(val)
    if isinstance(val, dict) and "__rat__" in val:
        return Fraction(val["__rat__"])
    raise TypeError(f"Expected exact rational representation, got {val!r}")
