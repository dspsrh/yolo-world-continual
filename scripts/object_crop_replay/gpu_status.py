#!/usr/bin/env python3
"""GPU status + occupancy preflight (Sections 7.1, 28, 29).

Reads (read-only) nvidia-smi and reports GPU utilisation, memory and the
list of processes.  Never kills anything.

Usage:
    gpu_status.py                      # print JSON status
    gpu_status.py --check-free --max-other-mb 2000 --self-pid <pid>
        -> exit 3 if a process *other than* our own tree uses > max-other-mb
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys


def _smi(query: str, extra: list[str] | None = None) -> list[list[str]]:
    cmd = ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"]
    if extra:
        cmd += extra
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {out.stderr.strip()}")
    rows = []
    for line in out.stdout.strip().splitlines():
        if line.strip():
            rows.append([c.strip() for c in line.split(",")])
    return rows


def status() -> dict:
    gpus = []
    for row in _smi("gpu=index,name,utilization.gpu,memory.used,memory.total,"
                    "temperature.gpu,power.draw"):
        idx, name, util, mem_used, mem_total, temp, power = (row + [""] * 7)[:7]
        gpus.append(dict(index=idx, name=name, util_pct=util,
                         mem_used_mb=mem_used, mem_total_mb=mem_total,
                         temp_c=temp, power_w=power))
    procs = []
    try:
        for row in _smi("compute-apps=pid,used_memory"):
            pid, mem = (row + ["", ""])[:2]
            procs.append(dict(pid=pid, used_memory_mb=mem))
    except RuntimeError:
        pass
    # attach owner where safely available
    for p in procs:
        try:
            pid = int(p["pid"])
            with open(f"/proc/{pid}/status") as f:
                for ln in f:
                    if ln.startswith("Uid:"):
                        p["uid"] = ln.split()[1]
                        break
            p["cmd"] = open(f"/proc/{pid}/cmdline").read().replace("\x00", " ").strip()[:200]
        except Exception:
            pass
    return {"gpus": gpus, "processes": procs}


def _pid_tree(root_pid: int) -> set[int]:
    """Best-effort set of pids in our own process subtree."""
    pids = {root_pid}
    try:
        children: dict[int, list[int]] = {}
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            pid = int(d)
            try:
                with open(f"/proc/{pid}/stat") as f:
                    parts = f.read().split()
                ppid = int(parts[3])
            except Exception:
                continue
            children.setdefault(ppid, []).append(pid)
        stack = [root_pid]
        while stack:
            cur = stack.pop()
            for ch in children.get(cur, []):
                if ch not in pids:
                    pids.add(ch)
                    stack.append(ch)
    except Exception:
        pass
    return pids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-free", action="store_true")
    ap.add_argument("--max-other-mb", type=float, default=2000.0)
    ap.add_argument("--self-pid", type=int, default=os.getpid())
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    try:
        st = status()
    except Exception as e:  # noqa: BLE001
        st = {"error": str(e)}
        print(json.dumps(st, indent=2))
        return 1

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(st, f, indent=2)

    if args.check_free:
        own = _pid_tree(args.self_pid)
        blocking = []
        for p in st.get("processes", []):
            try:
                pid = int(p["pid"])
                mem = float(p["used_memory_mb"])
            except (ValueError, KeyError):
                continue
            if pid in own:
                continue
            if mem > args.max_other_mb:
                blocking.append(p)
        st["blocking_processes"] = blocking
        print(json.dumps(st, indent=2))
        if blocking:
            print(f"[gpu_status] BLOCKED: {len(blocking)} unrelated process(es) "
                  f"exceed {args.max_other_mb} MB", file=sys.stderr)
            return 3
        return 0

    print(json.dumps(st, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
