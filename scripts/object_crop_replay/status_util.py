#!/usr/bin/env python3
"""Atomic JSON status helper for the master pipeline (Section 24).

Usage:
  status_util.py set <file> key=val [key=val ...]      # merge + atomic write
  status_util.py get <file> [key]                       # print value(s)
  status_util.py append-history <jsonl> key=val ...     # append one line
Values are parsed as int/float/bool/null when possible, else kept as str.
"""
from __future__ import annotations

import json
import os
import sys
import time


def _coerce(v: str):
    if v == "null":
        return None
    if v in ("true", "false"):
        return v == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def _kv(pairs):
    out = {}
    for p in pairs:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k] = _coerce(v)
    return out


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    cmd, path = sys.argv[1], sys.argv[2]
    if cmd == "set":
        data = {}
        if os.path.exists(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = {}
        data.update(_kv(sys.argv[3:]))
        data["update_time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        tmp = path + ".tmp"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
        return 0
    if cmd == "get":
        if not os.path.exists(path):
            return 1
        data = json.load(open(path))
        if len(sys.argv) >= 4:
            print(data.get(sys.argv[3], ""))
        else:
            print(json.dumps(data, indent=2))
        return 0
    if cmd == "append-history":
        rec = _kv(sys.argv[3:])
        rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return 0
    print(f"unknown cmd {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
