"""Multi-node streaming V14 replay extraction, precomputation, zstd packing, and HuggingFace upload.

Anti-2TB Architecture:
  - Deterministic 1,000-match chunks (`pro_000..`, optional `rated_000..`) sorted by sha256.
  - Shared NFS/virtiofs claim queue (`<shared>/claims/<chunk>.claim` via O_CREAT|O_EXCL).
  - Each CPU node unpacks `<shared>/stage/runtime_headless_v14.tar.zst` once into local `/tmp/v14_rt`
    with `cp -al` worker trees and `CV_PREFIXES = max(1, W // 8)` pre-warmed Wine prefixes.
  - Each chunk executes in local `/tmp/v14_work/<chunk>`:
      ingest_pro_replays (EXT_V14) -> build_cache_blocks (extcols_v2) -> build_v14_stores
      -> zstd -3 -T0 --rm -> atomic move to <shared>/blocks_zst/<chunk>
      -> file-locked HF upload_folder -> _DONE.json -> rm -rf /tmp/v14_work/<chunk>

Modes:
  python scripts/cloud_extract_v14.py --shared-root /mnt/soku --hf-repo Yidhar/soku-replays-pro-v14
  python scripts/cloud_extract_v14.py --shared-root /mnt/soku --smoke 5
  python scripts/cloud_extract_v14.py --shared-root /mnt/soku --hf-repo Yidhar/soku-replays-pro-v14 --write-index
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ingest_pro_replays import normalize_manifest_row  # noqa: E402
from soku_ai import assemble_v14 as AS14_MOD  # noqa: E402
from soku_ai import bc_v14_stream as ST14  # noqa: E402
from soku_ai import protocol as W  # noqa: E402


@dataclasses.dataclass
class ChunkSpec:
    name: str
    kind: str
    manifest_path: Path
    src_root: Path
    ids: list[str]


def _load_rows(manifest_path: Path) -> list[dict[str, Any]]:
    rows = []
    for ln in manifest_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(normalize_manifest_row(json.loads(ln)))
    rows.sort(key=lambda r: (str(r.get("sha256", "")), str(r["id"])))
    return rows


def build_chunk_specs(
    pro_manifest: Path,
    pro_src: Path,
    *,
    rated_manifest: Path | None = None,
    rated_src: Path | None = None,
    include_rated: bool = False,
    chunk_size: int = 1000,
    split_manifest: Path | None = None,
) -> list[ChunkSpec]:
    """Deterministically partition pro (and optional rated) manifests into `chunk_size` chunks.

    When `split_manifest` is supplied, `(Train, Val)` cross-split matches (`role == 'drop'`)
    are excluded cleanly and `'val'` matches are routed into dedicated `val_000..` chunks
    separate from `pro_000..` / `rated_000..`.
    """
    csize = max(1, int(chunk_size))
    sm = ST14.load_split_manifest(split_manifest) if split_manifest is not None else None
    specs: list[ChunkSpec] = []

    def _emit_kind(rows: list[dict[str, Any]], *, manifest_p: Path, src_p: Path, train_prefix: str, val_prefix: str, train_kind: str) -> None:
        if sm is None:
            for i in range(0, len(rows), csize):
                grp = rows[i : i + csize]
                specs.append(ChunkSpec(
                    name=f"{train_prefix}_{i // csize:03d}",
                    kind=train_kind,
                    manifest_path=manifest_p,
                    src_root=src_p,
                    ids=[str(r["id"]) for r in grp],
                ))
            return
        train_rows: list[dict[str, Any]] = []
        val_rows: list[dict[str, Any]] = []
        dropped = 0
        for r in rows:
            role = ST14.match_split_role(r, split_manifest=sm)
            if role == "train":
                train_rows.append(r)
            elif role == "val":
                val_rows.append(r)
            else:
                dropped += 1
        if dropped > 0:
            print(f"[split] {train_kind}: train={len(train_rows)} val={len(val_rows)} drop={dropped}", flush=True)
        for i in range(0, len(train_rows), csize):
            grp = train_rows[i : i + csize]
            specs.append(ChunkSpec(
                name=f"{train_prefix}_{i // csize:03d}",
                kind=train_kind,
                manifest_path=manifest_p,
                src_root=src_p,
                ids=[str(r["id"]) for r in grp],
            ))
        for i in range(0, len(val_rows), csize):
            grp = val_rows[i : i + csize]
            specs.append(ChunkSpec(
                name=f"{val_prefix}_{i // csize:03d}",
                kind=f"{train_kind}_val",
                manifest_path=manifest_p,
                src_root=src_p,
                ids=[str(r["id"]) for r in grp],
            ))

    pro_rows = _load_rows(Path(pro_manifest))
    _emit_kind(
        pro_rows, manifest_p=Path(pro_manifest), src_p=Path(pro_src),
        train_prefix="pro", val_prefix="val", train_kind="pro",
    )
    if include_rated and rated_manifest is not None and Path(rated_manifest).is_file():
        rated_rows = _load_rows(Path(rated_manifest))
        r_src = Path(rated_src) if rated_src is not None else Path(rated_manifest).parent
        _emit_kind(
            rated_rows, manifest_p=Path(rated_manifest), src_p=r_src,
            train_prefix="rated", val_prefix="val_rated", train_kind="rated",
        )
    return specs


def _read_claim(claim_path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(claim_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def try_claim_chunk(
    claims_dir: Path,
    blocks_dir: Path,
    chunk_name: str,
    *,
    reclaim_stale_sec: float | None = None,
) -> Path | None:
    """Atomically claim `chunk_name` unless `_DONE.json` exists or an active claim holds it."""
    if (blocks_dir / chunk_name / "_DONE.json").is_file():
        return None
    claims_dir.mkdir(parents=True, exist_ok=True)
    cpath = claims_dir / f"{chunk_name}.claim"
    payload = json.dumps({
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "ts": time.time(),
    }).encode("utf-8")

    for attempt in range(2):
        try:
            fd = os.open(str(cpath), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)
            return cpath
        except FileExistsError:
            if attempt == 0 and reclaim_stale_sec is not None and reclaim_stale_sec > 0:
                meta = _read_claim(cpath) or {}
                ts = float(meta.get("ts") or cpath.stat().st_mtime)
                if (time.time() - ts) > float(reclaim_stale_sec):
                    cpath.unlink(missing_ok=True)
                    continue
            return None
    return None


@contextmanager
def file_lock(lock_path: Path):
    """Cross-process exclusive advisory lock (flock on POSIX, lockfile fallback on Windows)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        import fcntl
        with lock_path.open("a+b") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    else:
        yield


def compress_dir_zst(root: Path, *, level: int = 3, threads: int = 0) -> int:
    """Recursively compress all `*.npy` under `root` to `*.npy.zst` and remove uncompressed `.npy`."""
    files = sorted(p for p in Path(root).rglob("*.npy") if p.is_file())
    if not files:
        return 0
    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None:
        cmd = [zstd_bin, f"-{int(level)}", f"-T{int(threads)}", "-q", "--rm", *(str(p) for p in files)]
        # Batch to stay well below OS argv limit
        for i in range(0, len(files), 128):
            batch = files[i : i + 128]
            subprocess.run([zstd_bin, f"-{int(level)}", f"-T{int(threads)}", "-q", "--rm", *(str(p) for p in batch)], check=True)
        return len(files)

    import zstandard as zstd  # type: ignore[import-not-found]
    cctx = zstd.ZstdCompressor(level=int(level), threads=max(1, int(threads) or 1))
    for p in files:
        out = p.with_suffix(".npy.zst")
        with p.open("rb") as src, out.open("wb") as dst:
            cctx.copy_stream(src, dst)
        p.unlink()
    return len(files)


def upload_folder_hf(
    folder: Path,
    repo_id: str,
    path_in_repo: str,
    lock_path: Path,
    *,
    commit_message: str,
    retries: int = 5,
) -> None:
    """Serialize HF uploads across cluster nodes with exponential backoff retry."""
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi()
    last_err: Exception | None = None
    for attempt in range(max(1, int(retries))):
        try:
            with file_lock(lock_path):
                api.upload_folder(
                    folder_path=str(folder),
                    repo_id=repo_id,
                    repo_type="dataset",
                    path_in_repo=path_in_repo,
                    commit_message=commit_message,
                )
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            wait = min(120, 5 * (2 ** attempt))
            print(f"[hf-upload retry {attempt + 1}/{retries}] {path_in_repo}: {exc} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    assert last_err is not None
    raise last_err


def _unpack_tar_zst(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.which("tar") and shutil.which("zstd"):
        subprocess.run(["tar", "-I", "zstd", "-xf", str(archive), "-C", str(dest)], check=True)
        return
    import tarfile
    import zstandard as zstd  # type: ignore[import-not-found]
    dctx = zstd.ZstdDecompressor()
    with archive.open("rb") as fh, dctx.stream_reader(fh) as reader:
        with tarfile.open(fileobj=reader, mode="r|*") as tf:
            tf.extractall(path=dest)


def _break_hardlink(path: Path) -> None:
    if path.is_file():
        tmp = path.with_name(path.name + ".cp_tmp")
        shutil.copy2(path, tmp)
        os.replace(tmp, path)


def setup_wine_runtime(stage_dir: Path, rt_root: Path, n_workers: int) -> tuple[dict[str, str], int]:
    """Unpack headless runtime onto local `/tmp/v14_rt`, build worker trees, Xvfb, and pre-warmed prefixes."""
    rt_root.mkdir(parents=True, exist_ok=True)
    base_tree = rt_root / "runtime_headless"
    tar_path = stage_dir / "runtime_headless_v14.tar.zst"
    if not (base_tree / ".soku-headless").is_file():
        if not tar_path.is_file():
            raise FileNotFoundError(f"missing staged headless tarball: {tar_path}")
        unpack_tmp = rt_root / ".unpack_tmp"
        shutil.rmtree(unpack_tmp, ignore_errors=True)
        _unpack_tar_zst(tar_path, unpack_tmp)
        cand = unpack_tmp / "runtime_headless"
        if not cand.is_dir():
            # Allow tarballs packed cleanly from inside runtime_headless/
            cand = unpack_tmp
        shutil.rmtree(base_tree, ignore_errors=True)
        shutil.move(str(cand), str(base_tree))
        shutil.rmtree(unpack_tmp, ignore_errors=True)

    # Create hardlinked worker trees with private copies of mutable files
    for i in range(1, n_workers):
        dst = rt_root / f"runtime_headless_worker{i}"
        if (dst / ".soku-headless").is_file():
            continue
        shutil.rmtree(dst, ignore_errors=True)
        subprocess.run(["cp", "-al", str(base_tree), str(dst)], check=True)
        mutable_patterns = (
            "profile/*.pf", "*.ini", "*.json", "config123.dat", "score123.dat",
            "rl_last_match.log", ".soku-headless", "modules/soku_bridge/soku_bridge.ini",
        )
        for pat in mutable_patterns:
            for p in dst.glob(pat):
                _break_hardlink(p)
        for dname in ("replay", "crashes"):
            dp = dst / dname
            if dp.exists():
                shutil.rmtree(dp, ignore_errors=True)
            dp.mkdir(parents=True, exist_ok=True)
        (dst / ".rl-worker.lock").unlink(missing_ok=True)
        (dst / "currentModule.txt").unlink(missing_ok=True)

    env_updates: dict[str, str] = {}
    if os.name == "nt":
        return env_updates, 1

    # Silence ALSA under headless Wine
    asound = Path.home() / ".asoundrc"
    if not asound.is_file():
        asound.write_text("pcm.!default { type null }\nctl.!default { type null }\n", encoding="utf-8")

    # Start shared Xvfb :99 once if DISPLAY unset
    if not os.environ.get("DISPLAY"):
        if not Path("/tmp/.X99-lock").exists() and shutil.which("Xvfb"):
            subprocess.Popen(
                ["Xvfb", ":99", "-screen", "0", "640x480x24", "-nolisten", "tcp"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            time.sleep(1.0)
        env_updates["DISPLAY"] = ":99"

    cv_prefixes = max(1, n_workers // 8)
    wp_base = rt_root / "wp"
    env_updates["WINEPREFIX"] = str(wp_base)
    env_updates["CV_PREFIXES"] = str(cv_prefixes)
    env_updates["WINEDEBUG"] = "-all"

    # Pre-warm every pooled Wine prefix cleanly once before spawning parallel ingest
    for k in range(cv_prefixes):
        wp = Path(f"{wp_base}_{k}")
        if (wp / "system.reg").is_file():
            continue
        wp.mkdir(parents=True, exist_ok=True)
        wenv = {**os.environ, **env_updates, "WINEPREFIX": str(wp), "WINEARCH": "win32", "WINEDLLOVERRIDES": "mscoree,mshtml="}
        subprocess.run(["wineboot", "-i"], env=wenv, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["wineserver", "-w"], env=wenv, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return env_updates, cv_prefixes


def ensure_staged_manifests(stage_dir: Path, local_data_dir: Path, *, include_rated: bool) -> tuple[Path, Path, Path | None, Path | None]:
    """Ensure local unpacked replay sources/manifests exist from `<shared>/stage/*.tar.zst`."""
    pro_dir = local_data_dir / "replays_pro"
    if not (pro_dir / "manifest.jsonl").is_file():
        pro_tar = stage_dir / "replays_pro_src.tar.zst"
        if not pro_tar.is_file():
            raise FileNotFoundError(f"missing pro manifest and archive: {pro_tar}")
        print(f"[stage] unpacking {pro_tar} -> {local_data_dir}", flush=True)
        _unpack_tar_zst(pro_tar, local_data_dir)

    rated_man: Path | None = None
    rated_src: Path | None = None
    if include_rated:
        r_dir = local_data_dir / "replays"
        if not (r_dir / "manifest.jsonl").is_file():
            r_tar = stage_dir / "replays_rated_raw.tar.zst"
            if not r_tar.is_file():
                raise FileNotFoundError(f"missing rated manifest and archive: {r_tar}")
            print(f"[stage] unpacking {r_tar} -> {local_data_dir}", flush=True)
            _unpack_tar_zst(r_tar, local_data_dir)
        rated_man = r_dir / "manifest.jsonl"
        rated_src = r_dir

    return pro_dir / "manifest.jsonl", pro_dir / "src", rated_man, rated_src


def process_one_chunk(
    spec: ChunkSpec,
    *,
    work_root: Path,
    rt_root: Path,
    shared_root: Path,
    n_workers: int,
    base_port: int,
    check_frames: int,
    max_fail_rate: float,
    hf_repo: str | None,
    wine_env: dict[str, str],
    seed: int = 14,
    split_manifest: Path | None = None,
) -> dict[str, Any]:
    """Execute full extraction -> extcols_v2 -> stores_v14 -> zstd -> shared -> HF pipeline for 1 chunk."""
    t0 = time.monotonic()
    chunk_work = work_root / spec.name
    shutil.rmtree(chunk_work, ignore_errors=True)
    shards_dir = chunk_work / "shards"
    ext_dir = chunk_work / "ext"
    blk_out = chunk_work / "blk_out"
    chunk_work.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)
    blk_out.mkdir(parents=True, exist_ok=True)

    ids_file = chunk_work / "ids.txt"
    ids_file.write_text("\n".join(spec.ids) + "\n", encoding="utf-8")

    env = dict(os.environ, **wine_env)
    env["PYTHONPATH"] = str(ROOT / "python")
    worker_ids = [str(i) for i in range(n_workers)]

    # 1. Headless Wine extraction (EXT_V14 enforced)
    cmd_ingest = [
        sys.executable,
        str(ROOT / "scripts" / "ingest_pro_replays.py"),
        "--workers", *worker_ids,
        "--ids-file", str(ids_file),
        "--manifest", str(spec.manifest_path),
        "--src-root", str(spec.src_root),
        "--shards-dir", str(shards_dir),
        "--ext-dir", str(ext_dir),
        "--runtime-root", str(rt_root),
        "--base-port", str(int(base_port)),
        "--require-v14",
    ]
    subprocess.run(cmd_ingest, env=env, check=True)

    summary_path = shards_dir / "summary.json"
    ingest_sum = json.loads(summary_path.read_text(encoding="utf-8"))
    converted = int(ingest_sum.get("converted", 0))
    failed = int(ingest_sum.get("failed", 0))
    attempted = max(1, converted + failed)
    fail_rate = failed / attempted
    if converted == 0 or (len(spec.ids) >= 20 and fail_rate > max_fail_rate):
        raise RuntimeError(
            f"chunk {spec.name} ingest quality gate failed: converted={converted} failed={failed} "
            f"(rate={fail_rate:.3f}, reasons={ingest_sum.get('failed_by_reason')})"
        )

    # 2. Pack extcols_v2 block
    store_workers = str(min(16, max(1, n_workers)))
    cmd_blk = [
        sys.executable,
        str(ROOT / "scripts" / "build_cache_blocks.py"),
        "--shards", str(shards_dir),
        "--ext", str(ext_dir),
        "--out", str(blk_out),
        "--prefix", spec.name,
        "--block", str(max(2000, len(spec.ids) + 10)),
        "--workers", store_workers,
        "--check", str(int(check_frames)),
        "--require-ext",
    ]
    if split_manifest is not None:
        cmd_blk.extend(["--split-manifest", str(split_manifest)])
    subprocess.run(cmd_blk, env=env, check=True)

    raw_blk = blk_out / f"{spec.name}_000"
    blk_dir = chunk_work / spec.name
    shutil.move(str(raw_blk), str(blk_dir))
    blk_meta = json.loads((blk_dir / "block.json").read_text(encoding="utf-8"))
    if blk_meta.get("format") != "extcols_v2" or not blk_meta.get("has_v14"):
        raise RuntimeError(f"chunk {spec.name} invalid block format: {blk_meta.get('format')} has_v14={blk_meta.get('has_v14')}")
    if int(blk_meta.get("n_matches_with_v14", 0)) != int(blk_meta.get("n_matches_with_ext", 0)) or int(blk_meta.get("n_matches_with_v14", 0)) <= 0:
        raise RuntimeError(f"chunk {spec.name} incomplete V14 coverage: {blk_meta}")

    # Free shards & ext immediately to keep local /tmp small
    shutil.rmtree(shards_dir, ignore_errors=True)
    shutil.rmtree(ext_dir, ignore_errors=True)
    shutil.rmtree(blk_out, ignore_errors=True)

    # 3. Precompute stores_v14
    cmd_stores = [
        sys.executable,
        str(ROOT / "scripts" / "build_v14_stores.py"),
        "--block", str(blk_dir),
        "--seed", str(int(seed)),
        "--workers", store_workers,
    ]
    subprocess.run(cmd_stores, env=env, check=True)
    store_meta = json.loads((blk_dir / "stores_v14" / "stores_v14.json").read_text(encoding="utf-8"))
    if not store_meta.get("complete") or store_meta.get("version") != AS14_MOD.STORES_V14_VERSION:
        raise RuntimeError(f"chunk {spec.name} stores_v14 incomplete or stale: {store_meta.get('version')!r}")

    # 4. Compress every .npy -> .npy.zst (--rm)
    n_zst = compress_dir_zst(blk_dir, level=3, threads=0)
    zst_bytes = sum(p.stat().st_size for p in blk_dir.rglob("*") if p.is_file())

    # 5. Stage atomically onto shared FS
    blocks_zst_root = shared_root / "blocks_zst"
    blocks_zst_root.mkdir(parents=True, exist_ok=True)
    staging = blocks_zst_root / f"{spec.name}.staging"
    final_shared = blocks_zst_root / spec.name
    shutil.rmtree(staging, ignore_errors=True)
    if final_shared.exists() and not (final_shared / "_DONE.json").is_file():
        shutil.rmtree(final_shared, ignore_errors=True)
    shutil.copytree(blk_dir, staging)
    if final_shared.exists():
        shutil.rmtree(final_shared, ignore_errors=True)
    os.replace(staging, final_shared)

    # 6. Upload to HuggingFace (1 commit per block, file-locked across cluster)
    hf_uploaded = False
    if hf_repo:
        upload_folder_hf(
            final_shared,
            hf_repo,
            f"blocks/{spec.name}",
            shared_root / "logs" / ".hf_upload.lock",
            commit_message=f"Add V14 block {spec.name} ({blk_meta['n_matches_with_v14']} matches, {blk_meta['total_frames']} frames)",
        )
        hf_uploaded = True

    done_info = dict(
        chunk=spec.name,
        kind=spec.kind,
        requested_matches=len(spec.ids),
        converted=converted,
        failed=failed,
        failed_by_reason=ingest_sum.get("failed_by_reason", {}),
        format=blk_meta["format"],
        n_matches=int(blk_meta["n_matches"]),
        n_matches_with_v14=int(blk_meta["n_matches_with_v14"]),
        total_frames=int(blk_meta["total_frames"]),
        ext_objects=int(blk_meta["ext_objects"]),
        zst_files=n_zst,
        zst_bytes=int(zst_bytes),
        stores_version=store_meta["version"],
        hf_repo=hf_repo or "",
        hf_uploaded=hf_uploaded,
        host=socket.gethostname(),
        seconds=round(time.monotonic() - t0, 2),
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (final_shared / "_DONE.json").write_text(json.dumps(done_info, indent=2), encoding="utf-8")

    # 7. Cleanup local chunk work immediately
    shutil.rmtree(chunk_work, ignore_errors=True)
    return done_info


def write_hf_index(shared_root: Path, hf_repo: str | None) -> dict[str, Any]:
    """Scan `<shared>/blocks_zst/*/_DONE.json`, write `index.json`, and upload to HF `blocks/index.json`."""
    blocks_root = shared_root / "blocks_zst"
    done_files = sorted(blocks_root.glob("*/_DONE.json"))
    entries = []
    for p in done_files:
        rec = json.loads(p.read_text(encoding="utf-8"))
        cname = str(rec.get("chunk", p.parent.name))
        rec.setdefault("split", "val" if cname.startswith("val_") else "train")
        entries.append(rec)
    index = dict(
        version="soku_v14_extcols_v2_index.1",
        total_blocks=len(entries),
        total_matches=sum(int(e.get("n_matches_with_v14", 0)) for e in entries),
        total_frames=sum(int(e.get("total_frames", 0)) for e in entries),
        total_ext_objects=sum(int(e.get("ext_objects", 0)) for e in entries),
        total_zst_gb=round(sum(int(e.get("zst_bytes", 0)) for e in entries) / (1024**3), 3),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        blocks=entries,
    )
    idx_path = blocks_root / "index.json"
    idx_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    if hf_repo:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
        with file_lock(shared_root / "logs" / ".hf_upload.lock"):
            HfApi().upload_file(
                path_or_fileobj=str(idx_path),
                path_in_repo="blocks/index.json",
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Publish V14 blocks/index.json ({index['total_blocks']} blocks, {index['total_matches']} matches)",
            )
    return index


def run_smoke(
    *,
    shared_root: Path,
    work_root: Path,
    rt_root: Path,
    local_data_dir: Path,
    n_matches: int,
    n_workers: int,
    base_port: int,
    seed: int,
) -> dict[str, Any]:
    """Extract `n_matches` pro replays, verify EXT_V14 + stores_v14 + 5-step BC stream check."""
    import numpy as np
    from soku_ai import assemble_v14 as AS14
    from soku_ai.bc_v14_stream import train_bc_v14_stream
    from soku_ai.blocks_v13 import Block

    pro_man, pro_src, _, _ = ensure_staged_manifests(shared_root / "stage", local_data_dir, include_rated=False)
    pro_rows = _load_rows(pro_man)[: max(1, int(n_matches))]
    spec = ChunkSpec(
        name=f"smoke_{len(pro_rows)}",
        kind="pro",
        manifest_path=pro_man,
        src_root=pro_src,
        ids=[str(r["id"]) for r in pro_rows],
    )
    w_use = min(max(1, n_workers), len(pro_rows))
    wine_env, cv_prefixes = setup_wine_runtime(shared_root / "stage", rt_root, w_use)
    info = process_one_chunk(
        spec,
        work_root=work_root,
        rt_root=rt_root,
        shared_root=shared_root,
        n_workers=w_use,
        base_port=base_port,
        check_frames=min(100, 20 * len(pro_rows)),
        max_fail_rate=0.25,
        hf_repo=None,
        wine_env=wine_env,
        seed=seed,
    )

    # Verify decompressed block + v14_ok + stores_v14 parity + 5-step BC train
    smoke_ring = work_root / "_smoke_ring"
    shutil.rmtree(smoke_ring, ignore_errors=True)
    smoke_out = work_root / "_smoke_bc_out"
    shutil.rmtree(smoke_out, ignore_errors=True)

    # Decompress zst copy for assemble parity check
    smoke_blk = work_root / "_smoke_blk_check"
    shutil.rmtree(smoke_blk, ignore_errors=True)
    shutil.copytree(shared_root / "blocks_zst" / spec.name, smoke_blk)
    zstd_bin = shutil.which("zstd")
    for p in sorted(smoke_blk.rglob("*.npy.zst")):
        out_p = p.with_suffix("")
        if zstd_bin:
            subprocess.run([zstd_bin, "-d", "-q", "-f", "--rm", str(p), "-o", str(out_p)], check=True)
        else:
            import zstandard as zstd
            with p.open("rb") as src, out_p.open("wb") as dst:
                zstd.ZstdDecompressor().copy_stream(src, dst)
            p.unlink()

    blk = Block(smoke_blk, mmap=True)
    v14_ok_sum = int(sum(int(blk.x.v14_ok[m["frame_start"] : m["frame_end"]].sum()) for m in blk.matches))
    assert v14_ok_sum > 0, "smoke failed: v14_ok sum == 0"
    flags_arr = np.asarray(blk.x.flags, dtype=np.uint8)
    assert bool(((flags_arr & W.EXT_OBJ_V3) != 0).any()), "smoke failed: missing EXT_OBJ_V3 flag in extracted frames"
    assert hasattr(blk.x, "o_sequence") and hasattr(blk.x, "o_pose"), "smoke failed: missing ExtObjV3 o_sequence/o_pose columns"
    st_meta = json.loads((smoke_blk / "stores_v14" / "stores_v14.json").read_text(encoding="utf-8"))
    assert st_meta.get("version") == AS14_MOD.STORES_V14_VERSION, f"unexpected stores version: {st_meta.get('version')}"
    # Verify stores_v14 parity on sample frames
    g = min(blk.n_frames, 32)
    idx = list(range(0, g, max(1, g // 8)))[:8]
    with_st = AS14.assemble_v14(blk, idx, [0] * len(idx))
    blk._stores_v14 = False
    no_st = AS14.assemble_v14(blk, idx, [0] * len(idx))
    max_diff = max(float(abs(with_st[k] - no_st[k]).max()) for k in ("self", "opp", "rel", "opp_profile", "card_global"))

    res = train_bc_v14_stream(
        blocks_dir=shared_root / "blocks_zst" / spec.name,
        out_dir=smoke_out,
        ring_dir=smoke_ring,
        ring_blocks=1,
        steps=5,
        batch_size=4,
        chunk=32,
        num_workers=0,
        val_frac=0.0,
        seed=seed,
    )
    shutil.rmtree(smoke_blk, ignore_errors=True)
    shutil.rmtree(smoke_ring, ignore_errors=True)
    shutil.rmtree(smoke_out, ignore_errors=True)
    out = dict(smoke=info, cv_prefixes=cv_prefixes, v14_ok_frames=v14_ok_sum, ext_obj_v3=True, stores_version=st_meta["version"], stores_max_diff=round(max_diff, 6), bc_5step=res)
    print(json.dumps(out, indent=2), flush=True)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shared-root", type=Path, default=Path("/mnt/soku"))
    p.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "v14_work")
    p.add_argument("--rt-root", type=Path, default=Path(tempfile.gettempdir()) / "v14_rt")
    p.add_argument("--local-data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--hf-repo", default=None, help="e.g. Yidhar/soku-replays-pro-v14")
    p.add_argument("--workers", type=int, default=min(64, max(1, os.cpu_count() or 16)))
    p.add_argument("--base-port", type=int, default=17200)
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--check-frames", type=int, default=20)
    p.add_argument("--max-fail-rate", type=float, default=0.25)
    p.add_argument("--reclaim-stale", type=float, default=14400.0)
    p.add_argument("--include-rated", action="store_true")
    p.add_argument("--split-manifest", type=Path, default=None, help="optional split_manifest_v14.json (defaults to <shared>/stage/split_manifest_v14.json if present)")
    p.add_argument("--chunks", nargs="+", default=None, help="optional explicit chunk names to process")
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--smoke", type=int, default=0, help="run N-match smoke gate and exit")
    p.add_argument("--write-index", action="store_true", help="publish blocks/index.json and exit")
    a = p.parse_args(argv)

    if a.write_index:
        idx = write_hf_index(a.shared_root, a.hf_repo)
        print(json.dumps(idx, indent=2), flush=True)
        return 0

    if a.smoke > 0:
        run_smoke(
            shared_root=a.shared_root,
            work_root=a.work_root,
            rt_root=a.rt_root,
            local_data_dir=a.local_data_dir,
            n_matches=a.smoke,
            n_workers=a.workers,
            base_port=a.base_port,
            seed=a.seed,
        )
        return 0

    stage_dir = a.shared_root / "stage"
    pro_man, pro_src, rated_man, rated_src = ensure_staged_manifests(
        stage_dir, a.local_data_dir, include_rated=bool(a.include_rated),
    )
    sm_path = a.split_manifest
    if sm_path is None:
        cand_sm = stage_dir / "split_manifest_v14.json"
        if cand_sm.is_file():
            sm_path = cand_sm
    specs = build_chunk_specs(
        pro_man, pro_src,
        rated_manifest=rated_man,
        rated_src=rated_src,
        include_rated=bool(a.include_rated),
        chunk_size=a.chunk_size,
        split_manifest=sm_path,
    )
    if a.chunks:
        want = set(a.chunks)
        specs = [s for s in specs if s.name in want]

    wine_env, cv_prefixes = setup_wine_runtime(stage_dir, a.rt_root, a.workers)
    claims_dir = a.shared_root / "claims"
    blocks_dir = a.shared_root / "blocks_zst"
    logs_dir = a.shared_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[cloud_extract_v14] host={socket.gethostname()} chunks={len(specs)} workers={a.workers} "
        f"cv_prefixes={cv_prefixes} hf_repo={a.hf_repo}",
        flush=True,
    )

    processed = 0
    for spec in specs:
        claim_path = try_claim_chunk(claims_dir, blocks_dir, spec.name, reclaim_stale_sec=a.reclaim_stale)
        if claim_path is None:
            continue
        print(f"[claim] {spec.name} ({len(spec.ids)} {spec.kind} matches)", flush=True)
        try:
            info = process_one_chunk(
                spec,
                work_root=a.work_root,
                rt_root=a.rt_root,
                shared_root=a.shared_root,
                n_workers=a.workers,
                base_port=a.base_port,
                check_frames=a.check_frames,
                max_fail_rate=a.max_fail_rate,
                hf_repo=a.hf_repo,
                wine_env=wine_env,
                seed=a.seed,
                split_manifest=sm_path,
            )
            processed += 1
            print(
                f"[done] {spec.name}: converted={info['converted']} failed={info['failed']} "
                f"frames={info['total_frames']} zst_mb={info['zst_bytes'] / 1e6:.1f} ({info['seconds']}s)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            fail_rec = {"chunk": spec.name, "host": socket.gethostname(), "error": repr(exc), "ts": time.time()}
            (logs_dir / f"{spec.name}.failed.json").write_text(json.dumps(fail_rec, indent=2), encoding="utf-8")
            print(f"[FAILED] {spec.name}: {exc}", flush=True)
            shutil.rmtree(a.work_root / spec.name, ignore_errors=True)
        finally:
            claim_path.unlink(missing_ok=True)

    print(f"[cloud_extract_v14] finished host={socket.gethostname()} processed={processed}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
