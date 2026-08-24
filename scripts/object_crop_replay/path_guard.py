#!/usr/bin/env python3
"""Home-directory write-boundary guard (Section 4.2).

A path is *safe to write* only when ALL of the following hold:
  * it is non-empty and not a root-level path;
  * its fully-resolved location (following symlinks on existing parents)
    is inside HOME_REAL;
  * it is NOT inside YOLO_IOD_ROOT (the strictly read-only reference repo);
  * no symlink on the path escapes HOME_REAL.

This module is deliberately dependency-free (stdlib only) so it can be
imported very early, before the venv / third-party packages exist.

CLI:
    python path_guard.py <path> [<path> ...]
        -> exit 0 if every path is safe, else exit 3 and print the reason.

    python path_guard.py --check-only <path>
        -> same, single path.

Environment:
    HOME_REAL      (optional) overrides realpath($HOME)
    YOLO_IOD_ROOT  (optional) read-only repo to forbid writes into
"""
from __future__ import annotations

import os
import sys


class PathGuardError(RuntimeError):
    pass


def _real(p: str) -> str:
    return os.path.realpath(os.path.abspath(os.path.expanduser(p)))


def home_real() -> str:
    hr = os.environ.get("HOME_REAL") or os.environ.get("HOME")
    if not hr:
        raise PathGuardError("HOME_REAL/HOME is not set")
    hr = _real(hr)
    if not hr or not os.path.isdir(hr):
        raise PathGuardError(f"HOME_REAL does not resolve to a directory: {hr}")
    return hr


def yolo_iod_root() -> str | None:
    v = os.environ.get("YOLO_IOD_ROOT")
    if not v:
        return None
    return _real(v)


def _is_within(child: str, parent: str) -> bool:
    """True if `child` is `parent` or lives inside it (both realpath'd)."""
    parent = parent.rstrip("/")
    if child == parent:
        return True
    return child.startswith(parent + "/")


def _nearest_existing_parent(path: str) -> str:
    p = path
    while True:
        if os.path.exists(p):
            return p
        parent = os.path.dirname(p)
        if parent == p:  # reached filesystem root
            return p
        p = parent


def resolve_write_target(path: str) -> str:
    """Resolve a would-be write target to an absolute real path.

    Resolves symlinks on the *nearest existing parent* so that a
    not-yet-created leaf is still validated against its real parent.
    """
    if path is None or str(path).strip() == "":
        raise PathGuardError("empty path")
    abspath = os.path.abspath(os.path.expanduser(str(path)))
    parent = _nearest_existing_parent(abspath)
    real_parent = os.path.realpath(parent)
    # Re-attach the not-yet-existing remainder to the resolved parent.
    remainder = os.path.relpath(abspath, parent)
    if remainder == ".":
        resolved = real_parent
    else:
        resolved = os.path.normpath(os.path.join(real_parent, remainder))
    return resolved


def assert_safe_write_path(path: str) -> str:
    """Raise PathGuardError unless `path` is safe to write. Returns resolved path."""
    if path is None or str(path).strip() == "":
        raise PathGuardError("refusing empty path")

    hr = home_real()
    iod = yolo_iod_root()
    resolved = resolve_write_target(path)

    # reject root-level / too-shallow paths
    if resolved in ("/", ""):
        raise PathGuardError(f"refusing root/empty path: {path!r} -> {resolved!r}")
    depth = len([c for c in resolved.split("/") if c])
    if depth < 2:
        raise PathGuardError(f"refusing too-shallow path: {resolved!r}")

    # must be inside HOME_REAL
    if not _is_within(resolved, hr):
        raise PathGuardError(
            f"path escapes HOME_REAL: {path!r} -> {resolved!r} (HOME_REAL={hr})"
        )

    # must not be inside the read-only reference repo
    if iod and os.path.exists(iod) and _is_within(resolved, iod):
        raise PathGuardError(
            f"path is inside YOLO_IOD_ROOT (read-only): {path!r} -> {resolved!r}"
        )

    # symlink-escape check along the whole abspath chain
    abspath = os.path.abspath(os.path.expanduser(str(path)))
    cur = abspath
    seen = set()
    while cur and cur != "/" and cur not in seen:
        seen.add(cur)
        if os.path.islink(cur):
            link_real = os.path.realpath(cur)
            if not _is_within(link_real, hr):
                raise PathGuardError(
                    f"symlink escapes HOME_REAL: {cur!r} -> {link_real!r}"
                )
            if iod and _is_within(link_real, iod):
                raise PathGuardError(
                    f"symlink points into YOLO_IOD_ROOT: {cur!r} -> {link_real!r}"
                )
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    return resolved


def is_safe_write_path(path: str) -> bool:
    try:
        assert_safe_write_path(path)
        return True
    except PathGuardError:
        return False


def _main(argv: list[str]) -> int:
    args = [a for a in argv if a != "--check-only"]
    if not args:
        print("usage: path_guard.py <path> [<path> ...]", file=sys.stderr)
        return 2
    bad = 0
    for p in args:
        try:
            resolved = assert_safe_write_path(p)
            print(f"OK   {p} -> {resolved}")
        except PathGuardError as e:
            print(f"FAIL {p}: {e}", file=sys.stderr)
            bad += 1
    return 0 if bad == 0 else 3


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
