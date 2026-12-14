"""Nebius Cloud CLI orchestrator for V14 CPU extraction and preemptible H200 BC training.

Runs Nebius CLI via WSL (`/home/yidhar/.nebius/bin/nebius`) on Windows or directly on POSIX,
with 5x retry + exponential backoff on transient `authentication handshake failed: EOF`.

Subcommands:
  check-quotas
  list-platforms
  create-fs   [--name soku-v14-shared --size-gib 1024]
  create-cpu  --name soku-v14-cpu-0 --fs-id <id> [--preset 64vcpu-256gb]
  create-gpu  --name soku-v14-gpu-0 --fs-id <id> [--preset 1gpu-16vcpu-200gb]
  status
  delete-cpus [--prefix soku-v14-cpu]
  delete-gpu  [--name soku-v14-gpu-0]
  watch-gpu   --name soku-v14-gpu-0 --train-cmd "<tmux/bc_v14 resume command>"
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from typing import Any

DEFAULT_PROJECT_ID = "project-e01nyj6hpa00d7cegm6q1p"   # eu-west1
DEFAULT_TENANT_ID = "tenant-e00kfs3v7x43mjz94s"
DEFAULT_SUBNET_ID = "vpcsubnet-e01c85xdd7v96nvcf1"
DEFAULT_PUBLIC_IMAGES = "project-e01public-images"
DEFAULT_NEBIUS_BIN = "/home/yidhar/.nebius/bin/nebius"
DEFAULT_USER_DATA = "/home/yidhar/v13-user-data.yaml"
SSH_KEY_WIN = r"C:\Users\yidhar\.ssh\id_rsa"


def _run_wsl_bash(script: str, *, timeout: float = 120.0) -> str:
    if os.name == "nt":
        proc = subprocess.run(
            ["wsl", "--", "bash", "-s"],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    else:
        proc = subprocess.run(
            ["bash", "-s"],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    if proc.returncode != 0:
        raise RuntimeError(f"nebius command failed (rc={proc.returncode}):\n{proc.stderr or proc.stdout}")
    return proc.stdout


def nebius_cmd(
    args: list[str],
    *,
    nebius_bin: str = DEFAULT_NEBIUS_BIN,
    json_out: bool = True,
    retries: int = 5,
    timeout: float = 120.0,
) -> Any:
    """Invoke Nebius CLI with 5x retry on transient gRPC EOF errors."""
    full = [nebius_bin, *args]
    if json_out and "--format" not in args:
        full.extend(["--format", "json"])
    cmd_line = "export PATH=\"/home/yidhar/.nebius/bin:$PATH\"\n" + " ".join(shlex.quote(x) for x in full)

    last_err: Exception | None = None
    for attempt in range(max(1, int(retries))):
        try:
            out = _run_wsl_bash(cmd_line, timeout=timeout)
            return json.loads(out) if json_out and out.strip() else out
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            msg = str(exc)
            transient = any(
                s in msg
                for s in (
                    "authentication handshake failed: EOF",
                    "Unavailable",
                    "DeadlineExceeded",
                    "connection reset by peer",
                )
            )
            if not transient or attempt + 1 >= retries:
                raise
            wait = 2 * (attempt + 1)
            print(f"[nebius retry {attempt + 1}/{retries}] {msg[:180]} (sleep {wait}s)", file=sys.stderr, flush=True)
            time.sleep(wait)
    assert last_err is not None
    raise last_err


def _extract_ip(inst: dict[str, Any]) -> str:
    for iface in inst.get("status", {}).get("network_interfaces", []) or []:
        pub = iface.get("public_ip_address", {}) or {}
        if pub.get("address"):
            return str(pub["address"]).split("/")[0]
    for iface in inst.get("spec", {}).get("network_interfaces", []) or []:
        pub = iface.get("public_ip_address", {}) or {}
        if pub.get("address"):
            return str(pub["address"]).split("/")[0]
    return ""


def _inst_state(inst: dict[str, Any]) -> str:
    return str(inst.get("status", {}).get("state", "UNKNOWN"))


def cmd_check_quotas(args) -> Any:
    return nebius_cmd(["quotas", "v1", "quota-allowance", "list", "--parent-id", args.tenant_id])


def cmd_list_platforms(args) -> Any:
    return nebius_cmd(["compute", "platform", "list", "--parent-id", args.project_id])


def cmd_status(args) -> dict[str, Any]:
    fs_list = nebius_cmd(["compute", "filesystem", "list", "--parent-id", args.project_id]).get("items", [])
    inst_list = nebius_cmd(["compute", "instance", "list", "--parent-id", args.project_id]).get("items", [])
    return {
        "filesystems": [
            {
                "id": f["metadata"]["id"],
                "name": f["metadata"]["name"],
                "size_gib": int(f["spec"].get("size_bytes", 0)) // (1024**3),
                "state": f.get("status", {}).get("state"),
            }
            for f in fs_list
        ],
        "instances": [
            {
                "id": i["metadata"]["id"],
                "name": i["metadata"]["name"],
                "state": _inst_state(i),
                "platform": i.get("spec", {}).get("resources", {}).get("platform"),
                "preset": i.get("spec", {}).get("resources", {}).get("preset"),
                "preemptible": bool(i.get("spec", {}).get("preemptible")),
                "ip": _extract_ip(i),
            }
            for i in inst_list
        ],
    }


def cmd_create_fs(args) -> Any:
    return nebius_cmd([
        "compute", "filesystem", "create",
        "--parent-id", args.project_id,
        "--name", args.name,
        "--size-gibibytes", str(int(args.size_gib)),
        "--type", "network_ssd",
    ])


def _create_instance_script(
    *,
    nebius_bin: str,
    project_id: str,
    name: str,
    platform: str,
    preset: str,
    boot_gib: int,
    image_family: str,
    subnet_id: str,
    fs_id: str,
    user_data_path: str,
    preemptible: bool,
) -> str:
    net_json = json.dumps([{"name": "eth0", "ip_address": {}, "public_ip_address": {}, "subnet_id": subnet_id}])
    fs_json = json.dumps([{"attach_mode": "read_write", "existing_filesystem": {"id": fs_id}, "mount_tag": "soku"}])
    mode_flag = "--preemptible-on-preemption stop" if preemptible else "--on-demand"
    return f"""set -euo pipefail
export PATH="/home/yidhar/.nebius/bin:$PATH"
{shlex.quote(nebius_bin)} compute instance create \\
  --parent-id {shlex.quote(project_id)} \\
  --name {shlex.quote(name)} \\
  --resources-platform {shlex.quote(platform)} \\
  --resources-preset {shlex.quote(preset)} \\
  {mode_flag} \\
  --boot-disk-managed-disk-name {shlex.quote(name + "-boot")} \\
  --boot-disk-managed-disk-type network_ssd \\
  --boot-disk-managed-disk-size-gibibytes {int(boot_gib)} \\
  --boot-disk-managed-disk-source-image-family-image-family {shlex.quote(image_family)} \\
  --boot-disk-managed-disk-source-image-family-parent-id {shlex.quote(DEFAULT_PUBLIC_IMAGES)} \\
  --boot-disk-attach-mode READ_WRITE \\
  --network-interfaces {shlex.quote(net_json)} \\
  --filesystems {shlex.quote(fs_json)} \\
  --cloud-init-user-data "$(cat {shlex.quote(user_data_path)})" \\
  --format json
"""


def _create_vm_with_retry(script: str, retries: int = 5) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            out = _run_wsl_bash(script, timeout=180.0)
            return json.loads(out) if out.strip() else {}
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            msg = str(exc)
            if "authentication handshake failed: EOF" in msg or "Unavailable" in msg:
                wait = 2 * (attempt + 1)
                print(f"[nebius retry {attempt + 1}/{retries}] {msg[:160]} (sleep {wait}s)", file=sys.stderr, flush=True)
                time.sleep(wait)
                continue
            raise
    assert last_err is not None
    raise last_err


def cmd_create_cpu(args) -> Any:
    script = _create_instance_script(
        nebius_bin=args.nebius_bin,
        project_id=args.project_id,
        name=args.name,
        platform=args.platform,
        preset=args.preset,
        boot_gib=args.boot_gib,
        image_family="ubuntu24.04-driverless",
        subnet_id=args.subnet_id,
        fs_id=args.fs_id,
        user_data_path=args.user_data,
        preemptible=False,
    )
    return _create_vm_with_retry(script)


def cmd_create_gpu(args) -> Any:
    script = _create_instance_script(
        nebius_bin=args.nebius_bin,
        project_id=args.project_id,
        name=args.name,
        platform=args.platform,
        preset=args.preset,
        boot_gib=args.boot_gib,
        image_family="ubuntu24.04-cuda12",
        subnet_id=args.subnet_id,
        fs_id=args.fs_id,
        user_data_path=args.user_data,
        preemptible=True,
    )
    return _create_vm_with_retry(script)


def _delete_instances(items: list[dict[str, Any]], names_or_prefix: str, *, exact: bool = False) -> list[str]:
    deleted = []
    for inst in items:
        nm = inst["metadata"]["name"]
        match = (nm == names_or_prefix) if exact else nm.startswith(names_or_prefix)
        if not match:
            continue
        iid = inst["metadata"]["id"]
        nebius_cmd(["compute", "instance", "delete", "--id", iid], json_out=False)
        deleted.append(f"{nm} ({iid})")
    return deleted


def cmd_delete_cpus(args) -> dict[str, Any]:
    items = nebius_cmd(["compute", "instance", "list", "--parent-id", args.project_id]).get("items", [])
    return {"deleted": _delete_instances(items, args.prefix, exact=False)}


def cmd_delete_gpu(args) -> dict[str, Any]:
    items = nebius_cmd(["compute", "instance", "list", "--parent-id", args.project_id]).get("items", [])
    return {"deleted": _delete_instances(items, args.name, exact=True)}


def ssh_exec(ip: str, remote_cmd: str, *, key_path: str = SSH_KEY_WIN, timeout: float = 120.0) -> str:
    cmd = [
        "ssh",
        "-i", key_path,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        f"ubuntu@{ip}",
        remote_cmd,
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ssh {ip} failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
    return proc.stdout


def cmd_watch_gpu(args) -> dict[str, Any]:
    """Watch preemptible GPU VM; on STOPPED/preemption, start VM, ensure /mnt/soku mounted, resume BC."""
    print(f"[watch-gpu] watching {args.name} every {args.poll_sec}s", flush=True)
    restarts = 0
    while True:
        st = cmd_status(args)
        matches = [i for i in st["instances"] if i["name"] == args.name]
        if not matches:
            return {"status": "missing", "restarts": restarts}
        inst = matches[0]
        state = inst["state"]
        ip = inst["ip"]
        if state == "STOPPED":
            restarts += 1
            print(f"[watch-gpu] {args.name} STOPPED (preempted #{restarts}) -> starting", flush=True)
            nebius_cmd(["compute", "instance", "start", "--id", inst["id"]], json_out=False)
            time.sleep(20)
            continue
        if state == "RUNNING" and ip:
            # Check if DONE marker exists or training process died
            probe = (
                "if [ -f /mnt/soku/checkpoints/v14_bc_config_c/final.pt ]; then echo FINISHED; "
                "elif pgrep -f 'soku_ai.bc_v14' >/dev/null 2>&1; then echo ALIVE; "
                "else echo DOWN; fi"
            )
            try:
                res = ssh_exec(ip, probe, timeout=30.0).strip().splitlines()[-1]
            except Exception as exc:  # noqa: BLE001
                print(f"[watch-gpu] ssh probe pending: {exc}", flush=True)
                time.sleep(args.poll_sec)
                continue
            if res == "FINISHED":
                return {"status": "finished", "restarts": restarts, "ip": ip}
            if res == "DOWN" and args.train_cmd:
                print(f"[watch-gpu] launching/resuming training on {ip}", flush=True)
                resume_wrap = (
                    "sudo mkdir -p /mnt/soku && "
                    "(mountpoint -q /mnt/soku || sudo mount -t virtiofs soku /mnt/soku) && "
                    + args.train_cmd
                )
                ssh_exec(ip, resume_wrap, timeout=60.0)
        time.sleep(args.poll_sec)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-id", default=DEFAULT_PROJECT_ID)
    p.add_argument("--tenant-id", default=DEFAULT_TENANT_ID)
    p.add_argument("--subnet-id", default=DEFAULT_SUBNET_ID)
    p.add_argument("--nebius-bin", default=DEFAULT_NEBIUS_BIN)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check-quotas")
    sub.add_parser("list-platforms")
    sub.add_parser("status")

    p_fs = sub.add_parser("create-fs")
    p_fs.add_argument("--name", default="soku-v14-shared")
    p_fs.add_argument("--size-gib", type=int, default=1024)

    p_cpu = sub.add_parser("create-cpu")
    p_cpu.add_argument("--name", required=True)
    p_cpu.add_argument("--fs-id", required=True)
    p_cpu.add_argument("--platform", default="cpu-d3")
    p_cpu.add_argument("--preset", default="64vcpu-256gb")
    p_cpu.add_argument("--boot-gib", type=int, default=100)
    p_cpu.add_argument("--user-data", default=DEFAULT_USER_DATA)

    p_gpu = sub.add_parser("create-gpu")
    p_gpu.add_argument("--name", default="soku-v14-gpu-0")
    p_gpu.add_argument("--fs-id", required=True)
    p_gpu.add_argument("--platform", default="gpu-h200-sxm")
    p_gpu.add_argument("--preset", default="1gpu-16vcpu-200gb")
    p_gpu.add_argument("--boot-gib", type=int, default=400)
    p_gpu.add_argument("--user-data", default=DEFAULT_USER_DATA)

    p_dcpu = sub.add_parser("delete-cpus")
    p_dcpu.add_argument("--prefix", default="soku-v14-cpu")

    p_dgpu = sub.add_parser("delete-gpu")
    p_dgpu.add_argument("--name", default="soku-v14-gpu-0")

    p_wgpu = sub.add_parser("watch-gpu")
    p_wgpu.add_argument("--name", default="soku-v14-gpu-0")
    p_wgpu.add_argument("--poll-sec", type=float, default=60.0)
    p_wgpu.add_argument("--train-cmd", default="")

    a = p.parse_args(argv)
    dispatch = {
        "check-quotas": cmd_check_quotas,
        "list-platforms": cmd_list_platforms,
        "status": cmd_status,
        "create-fs": cmd_create_fs,
        "create-cpu": cmd_create_cpu,
        "create-gpu": cmd_create_gpu,
        "delete-cpus": cmd_delete_cpus,
        "delete-gpu": cmd_delete_gpu,
        "watch-gpu": cmd_watch_gpu,
    }
    res = dispatch[a.cmd](a)
    print(json.dumps(res, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
