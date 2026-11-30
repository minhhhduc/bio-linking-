"""Tiny helpers shared by the renderer."""

from __future__ import annotations

import hashlib
import re

from .data import TEMPLATES


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "encoder"


def digest(name: str) -> str:
    """Content hash so a deploy never serves a cached older asset."""
    return hashlib.sha256((TEMPLATES / name).read_bytes()).hexdigest()[:10]
