"""Monitor Coder A100 training runs and fetch best_eval.pt checkpoints."""
from __future__ import annotations

import base64
import gzip
import hashlib
import os
import subprocess
import sys
import time


SSH_OPTS = [
    "-T",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
]


def run_ssh(cmd: str, timeout: int = 30) -> str:
    return subprocess.check_output(
        ["ssh", *SSH_OPTS, "a100", cmd],
        text=True,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )


def pull_remote_file(remote_path: str, local_path: str, weights_only: bool = True) -> bool:
    """Atomic snapshot + gzip + base64 + sha256 pull (immune to SFTP hangs & live overwrites).

    When `weights_only=True` (default), strips Adam optimizer tensors on remote (~6MB gz -> fast).
    """
    snap = f"/tmp/oc2_pull_{os.getpid()}.pt.gz"
    if weights_only:
        py_snip = (
            "import gzip, io, os, sys, torch; "
            "p = os.path.expanduser(sys.argv[1]); "
            "c = torch.load(p, map_location='cpu', weights_only=False); "
            "c.pop('optimizer', None); "
            "b = io.BytesIO(); torch.save(c, b); "
            "open(sys.argv[2], 'wb').write(gzip.compress(b.getvalue(), 6))"
        )
        prep_cmd = (
            f"~/overcooked-agent/.venv_a100/bin/python -c \"{py_snip}\" \"{remote_path}\" \"{snap}\" "
            f"&& sha256sum {snap} && stat -c %s {snap}"
        )
    else:
        prep_cmd = (
            f"gzip -c \"{remote_path}\" > {snap} && sha256sum {snap} && stat -c %s {snap}"
        )
    try:
        meta = run_ssh(prep_cmd, timeout=60).strip().splitlines()
    except subprocess.CalledProcessError:
        return False
    if len(meta) < 2:
        return False
    remote_sha = meta[0].split()[0]
    remote_sz = int(meta[1].strip())
    t0 = time.time()
    proc = subprocess.run(
        ["ssh", *SSH_OPTS, "a100", f"base64 -w0 {snap} && rm -f {snap}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=240,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"base64 transfer failed: {proc.stderr.decode(errors='ignore')}")
    gz_raw = base64.b64decode(proc.stdout)
    local_sha = hashlib.sha256(gz_raw).hexdigest()
    if len(gz_raw) != remote_sz or local_sha != remote_sha:
        raise RuntimeError(f"Integrity check failed for {remote_path}: size {len(gz_raw)}/{remote_sz}, sha {local_sha[:12]}/{remote_sha[:12]}")
    raw = gzip.decompress(gz_raw)
    tmp = local_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(raw)
    os.replace(tmp, local_path)
    print(f"[pull] Verified {local_path} ({len(raw)/1e6:.2f} MB / {len(gz_raw)/1e6:.2f} MB gz in {time.time()-t0:.1f}s, sha256={local_sha[:12]})")
    return True


def main():
    out = run_ssh(
        "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader; "
        "echo '=== PROCESSES ==='; "
        "ps -ef | grep 'oc2_rl/train.py' | grep -v grep || true; "
        "echo '=== RUNS ==='; "
        "for d in ~/overcooked-agent/runs/*/; do "
        "  [ -d \"$d\" ] || continue; "
        "  echo \"--- $d ---\"; "
        "  tail -n 3 \"${d}metrics.jsonl\" 2>/dev/null || true; "
        "done"
    )
    print(out)

    if "--pull" in sys.argv:
        full_ckpt = "--full" in sys.argv
        os.makedirs("checkpoints/a100", exist_ok=True)
        runs_raw = run_ssh("ls -1d ~/overcooked-agent/runs/*/ 2>/dev/null || true").strip().splitlines()
        for r in runs_raw:
            r_clean = r.rstrip("/")
            name = os.path.basename(r_clean)
            dst = os.path.join("checkpoints", "a100", f"{name}_best_eval.pt")
            ok = pull_remote_file(f"{r_clean}/best_eval.pt", dst, weights_only=not full_ckpt)
            if not ok:
                print(f"[pull] No best_eval.pt yet in {name}")


if __name__ == "__main__":
    main()
