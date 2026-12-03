"""The device label a run records, looked up in exactly one place.

Every result records the adapter's own name so a timing can be traced to a
card. Nine tools carried their own two-line copy of this lookup; the fact is
the same for all of them, so it lives here.
"""
from __future__ import annotations


def device_name(dev) -> str:
    """The adapter's own name ("NVIDIA GeForce RTX 5090"), never a guess."""
    info = getattr(dev.adapter, "info", {})
    return str(info.get("device")) if hasattr(info, "get") else str(info)
