"""A transparent, write-staging AnnData-like proxy for the verb facade (ADR 0013).

The verb facade runs a low-level entry point unchanged and lets it write into
this proxy instead of the caller's object. Reads fall through to the real
object, with array-valued inputs exposed as read-only views so an engine cannot
mutate the caller's data in place. Slot writes and ``uns['statools']`` land in
an in-memory overlay; nothing touches the real object until the facade commits
the outputs under their role names, or drops them on failure.

The proxy is deliberately not a ``dict``: the existing entry points choose
their array form with ``isinstance(data, dict)``, so an object proxy must take
the AnnData-like path without adding an ``anndata`` import or type check.
"""
from __future__ import annotations

from collections.abc import MutableMapping

import numpy as np

from statools import _resolve

#: Every writable AnnData slot the proxy overlays, in a stable order.
SLOTS = ("obs", "obsm", "layers", "obsp", "uns")


def _readonly(value):
    """Return a read-only view of an array (or of a ``.values`` array).

    The view carries ``writeable=False``; the source array keeps whatever flags
    it had, so the caller's object is not altered by reading through the proxy.
    Non-array values (strings, dicts, sparse matrices) are returned unchanged.
    """
    if isinstance(value, np.ndarray):
        view = value.view()
        view.flags.writeable = False
        return view
    values = getattr(value, "values", None)
    if isinstance(values, np.ndarray):
        return _readonly(values)
    return value


class _SlotMap(MutableMapping):
    """One overlay layer over a real AnnData slot.

    Overlay keys win over underlying ones. Deleting an underlying key adds a
    tombstone visible only through this view, so the real mapping keeps the
    key; assigning the key again clears that tombstone.
    """

    def __init__(self, underlying, overlay, hidden):
        self._underlying = underlying
        self._overlay = overlay
        self._hidden = hidden

    def __getitem__(self, key):
        if key in self._overlay:
            return self._overlay[key]
        if key in self._hidden:
            raise KeyError(key)
        return _readonly(self._underlying[key])

    def __setitem__(self, key, value):
        self._overlay[key] = value
        self._hidden.discard(key)

    def __delitem__(self, key):
        if key not in self:
            raise KeyError(key)
        self._overlay.pop(key, None)
        if key in self._underlying:
            self._hidden.add(key)

    def __iter__(self):
        seen = set(self._overlay)
        yield from self._overlay
        for key in self._underlying:
            if key not in seen and key not in self._hidden:
                seen.add(key)
                yield key

    def __len__(self):
        count = len(self._overlay)
        for key in self._underlying:
            if key not in self._overlay and key not in self._hidden:
                count += 1
        return count

    def __contains__(self, key):
        if key in self._overlay:
            return True
        if key in self._hidden:
            return False
        return key in self._underlying


class StagingAnnData:
    """AnnData-like write proxy: reads real, writes overlay, commits once.

    Use :meth:`outputs` to hand the staged results to :func:`commit_outputs`,
    or :meth:`published` to read the provenance the low-level run recorded in
    the overlay's ``uns['statools']``.
    """

    def __init__(self, real):
        self._real = real
        self._overlay = {slot: {} for slot in SLOTS}
        self._hidden = {slot: set() for slot in SLOTS}
        self._maps = {}

    def _slot(self, slot):
        mapping = self._maps.get(slot)
        if mapping is None:
            mapping = _SlotMap(getattr(self._real, slot),
                               self._overlay[slot], self._hidden[slot])
            self._maps[slot] = mapping
        return mapping

    @property
    def obs(self):
        return self._slot("obs")

    @property
    def obsm(self):
        return self._slot("obsm")

    @property
    def layers(self):
        return self._slot("layers")

    @property
    def obsp(self):
        return self._slot("obsp")

    @property
    def uns(self):
        return self._slot("uns")

    @property
    def X(self):
        """Read-only view of a dense ``real.X``; sparse matrices pass through."""
        value = self._real.X
        if isinstance(value, np.ndarray):
            return _readonly(value)
        return value

    @property
    def n_obs(self):
        try:
            return self._real.n_obs
        except AttributeError:
            return len(self._real.obs)

    @property
    def n_vars(self):
        try:
            return self._real.n_vars
        except AttributeError:
            return len(self._real.var)

    def __getattr__(self, name):
        value = getattr(self._real, name)
        if isinstance(value, np.ndarray):
            return _readonly(value)
        return value

    def outputs(self):
        """Shallow copies of each overlay slot, keeping the output objects."""
        return {slot: dict(self._overlay[slot]) for slot in SLOTS}

    def published(self):
        """The provenance staged in ``uns['statools']``, or ``None``."""
        return self._overlay["uns"].get("statools")


def _staged(spec, outputs, targets):
    """Validate one proxy's outputs against the spec and return staged rows."""
    staged = []
    for role, entry in spec.result_roles.items():
        slot, low_key, optional = entry
        values = outputs.get(slot, {})
        if low_key in values:
            staged.append((role, slot, targets[role][1], values[low_key]))
        elif not optional:
            raise RuntimeError(
                f"{spec.method}: result role {role!r} did not write "
                f"{slot}[{low_key!r}], which result_roles requires")
    return staged


def _commit_staged(real, spec, staged):
    written = {}
    for role, slot, final_key, value in staged:
        getattr(real, slot)[final_key] = value
        written[role] = (slot, final_key)
    return written, _resolve.cleanup_keys(spec, written)


def commit_outputs(real, spec, outputs, key_added=None):
    """Write staged role outputs onto ``real`` and return what to clean up.

    All roles are validated before any write, so a missing required output
    raises ``RuntimeError`` and leaves ``real`` untouched. Present outputs are
    assigned with their existing object identities under the keys from
    ``_resolve.role_keys`` (``key_added`` renames only the primary role).
    Returns ``(written, cleanup)``: ``written`` maps role to
    ``(slot, final_key)``, ``cleanup`` lists stale default ``(slot, key)``
    pairs to remove afterwards.
    """
    targets = _resolve.role_keys(spec, key_added)
    staged = _staged(spec, outputs, targets)
    return _commit_staged(real, spec, staged)


def commit_many(reals, spec, outputs_by_name, key_added=None):
    """Validate every object's outputs before writing any of them.

    Multi-object methods return one proxy per caller object. Every proxy is
    checked against ``spec`` first, so a missing role on the last object cannot
    leave the earlier objects partially written. Returns ``{name: (written,
    cleanup)}`` with the same entries as :func:`commit_outputs`.
    """
    targets = _resolve.role_keys(spec, key_added)
    prepared = {}
    for name in reals:
        outputs = outputs_by_name.get(name)
        if outputs is None:
            raise RuntimeError(
                f"{spec.method}: no staged outputs for object {name!r}")
        prepared[name] = _staged(spec, outputs, targets)
    return {
        name: _commit_staged(real, spec, prepared[name])
        for name, real in reals.items()
    }
