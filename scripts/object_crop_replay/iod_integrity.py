#!/usr/bin/env python3
"""Integrity snapshot / verification for the READ-ONLY YOLO_IOD_ROOT (Section 5).

YOLO_IOD_ROOT itself may or may not be a git repo (here it is a plain
directory that *contains* a git repo).  We therefore build a manifest of
every file (relative path, size, mtime, and sha256 for files < SMALL_MAX
bytes) so we can prove the tree is byte-for-byte unchanged before vs.
after the experiment.  We additionally record any nested git repo state.

Usage:
    iod_integrity.py snapshot --root <iod_root> --out baseline.json
    iod_integrity.py verify   --root <iod_root> --baseline baseline.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

SMALL_MAX = 4 * 1024 * 1024  # hash files up to 4 MB (skip GB checkpoints)

# For FAST verification we only content-hash "relevant" source/config files
# and skip the enormous data/work_dirs/weights trees (stat-only there).
RELEVANT_EXTS = {".py", ".json", ".yaml", ".yml", ".txt", ".md", ".sh",
                 ".cfg", ".toml", ".ini", ".pyx", ".c", ".h", ".cpp"}
HEAVY_TOP_DIRS = {"data", "work_dirs", "weights", "change_dist_calc"}
RELEVANT_HASH_MAX = 64 * 1024 * 1024


def _is_relevant(rel: str) -> bool:
    parts = rel.split(os.sep)
    # skip anything under a heavy top-level dir (of YOLO_IOD_ROOT or its
    # nested repo) or inside a .git directory
    for i, p in enumerate(parts[:-1]):
        if p in HEAVY_TOP_DIRS or p == ".git":
            return False
    ext = os.path.splitext(rel)[1].lower()
    return ext in RELEVANT_EXTS


def _sha256(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _git(root: str, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", root, *args],
            capture_output=True, text=True, timeout=60,
        )
        if out.returncode != 0:
            return None
        return out.stdout.strip()
    except Exception:
        return None


def _find_nested_git_repos(root: str) -> list[str]:
    repos = []
    for dirpath, dirnames, _ in os.walk(root):
        if ".git" in dirnames or os.path.isdir(os.path.join(dirpath, ".git")):
            repos.append(dirpath)
            # do not descend into the repo's own .git
        if ".git" in dirnames:
            dirnames.remove(".git")
    return sorted(repos)


def build_manifest(root: str) -> dict:
    root = os.path.realpath(root)
    files: dict[str, dict] = {}
    n_files = 0
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(root):
        # keep .git contents out of the per-file manifest (huge, volatile);
        # nested git state is captured separately.
        dirnames.sort()
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            if rel.split(os.sep)[0:1] == [".git"] or f"{os.sep}.git{os.sep}" in f"{os.sep}{rel}":
                pass  # still record .git files for full integrity
            try:
                st = os.lstat(full)
            except OSError:
                continue
            entry = {
                "size": st.st_size,
                "mtime": round(st.st_mtime, 3),
                "mode": oct(st.st_mode),
                "is_symlink": os.path.islink(full),
            }
            if os.path.islink(full):
                entry["link_target"] = os.readlink(full)
            elif st.st_size <= SMALL_MAX:
                entry["sha256"] = _sha256(full)
            files[rel] = entry
            n_files += 1
            total_bytes += st.st_size

    nested = {}
    for repo in _find_nested_git_repos(root):
        rel = os.path.relpath(repo, root)
        nested[rel] = {
            "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": _git(repo, "status", "--porcelain"),
            "diff_stat": _git(repo, "diff", "--stat"),
        }

    return {
        "root": root,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_files": n_files,
        "total_bytes": total_bytes,
        "small_max_hashed_bytes": SMALL_MAX,
        "nested_git": nested,
        "files": files,
    }


def _fast_index(root: str) -> dict:
    """Stat-only index (+ sha256 for RELEVANT small files) of the tree."""
    root = os.path.realpath(root)
    files: dict[str, dict] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            entry = {"size": st.st_size, "mtime": round(st.st_mtime, 3),
                     "is_symlink": os.path.islink(full)}
            if (not entry["is_symlink"] and _is_relevant(rel)
                    and st.st_size <= RELEVANT_HASH_MAX):
                entry["sha256"] = _sha256(full)
            files[rel] = entry
    return files


def verify(root: str, baseline: dict, fast: bool = True) -> tuple[bool, list[str]]:
    diffs: list[str] = []
    base_files = baseline.get("files", {})
    if fast:
        cur_files = _fast_index(root)
        current_nested = {}
        for repo in _find_nested_git_repos(root):
            rel = os.path.relpath(repo, root)
            current_nested[rel] = {
                "commit": _git(repo, "rev-parse", "HEAD"),
                "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
                "status_porcelain": _git(repo, "status", "--porcelain"),
            }
        current = {"nested_git": current_nested}
    else:
        current = build_manifest(root)
        cur_files = current.get("files", {})

    for rel, b in base_files.items():
        if rel not in cur_files:
            diffs.append(f"DELETED: {rel}")
            continue
        c = cur_files[rel]
        if b.get("size") != c.get("size"):
            diffs.append(f"SIZE CHANGED: {rel} {b.get('size')} -> {c.get('size')}")
        if "sha256" in b and "sha256" in c and b["sha256"] != c["sha256"]:
            diffs.append(f"CONTENT CHANGED (sha256): {rel}")
        if b.get("is_symlink") != c.get("is_symlink"):
            diffs.append(f"SYMLINK FLAG CHANGED: {rel}")
    for rel in cur_files:
        if rel not in base_files:
            diffs.append(f"ADDED: {rel}")

    # nested git state
    for rel, b in baseline.get("nested_git", {}).items():
        c = current.get("nested_git", {}).get(rel)
        if c is None:
            diffs.append(f"NESTED GIT REMOVED: {rel}")
            continue
        if b.get("commit") != c.get("commit"):
            diffs.append(f"NESTED GIT COMMIT CHANGED: {rel} {b.get('commit')} -> {c.get('commit')}")
        if (b.get("status_porcelain") or "") != (c.get("status_porcelain") or ""):
            diffs.append(f"NESTED GIT WORKTREE CHANGED: {rel}")

    return (len(diffs) == 0, diffs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("snapshot")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)

    v = sub.add_parser("verify")
    v.add_argument("--root", required=True)
    v.add_argument("--baseline", required=True)
    v.add_argument("--report", default=None, help="optional path to write diff report")
    v.add_argument("--full", action="store_true",
                   help="hash every small file (slow); default is fast stat+relevant-hash")

    args = ap.parse_args()

    if args.cmd == "snapshot":
        man = build_manifest(args.root)
        # path_guard is enforced by the caller/shell; still avoid clobbering IOD.
        with open(args.out, "w") as f:
            json.dump(man, f, indent=2)
        print(f"[iod_integrity] snapshot: {man['n_files']} files, "
              f"{man['total_bytes']} bytes -> {args.out}")
        return 0

    if args.cmd == "verify":
        with open(args.baseline) as f:
            baseline = json.load(f)
        ok, diffs = verify(args.root, baseline, fast=not args.full)
        if args.report:
            with open(args.report, "w") as f:
                f.write("YOLO_IOD_ROOT integrity verification\n")
                f.write(f"root: {args.root}\n")
                f.write(f"baseline: {args.baseline}\n")
                f.write(f"unchanged: {ok}\n\n")
                for d in diffs:
                    f.write(d + "\n")
        if ok:
            print("[iod_integrity] UNCHANGED: YOLO_IOD_ROOT matches baseline.")
            return 0
        print(f"[iod_integrity] CHANGED: {len(diffs)} difference(s) detected!",
              file=sys.stderr)
        for d in diffs[:50]:
            print("  " + d, file=sys.stderr)
        return 4

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
