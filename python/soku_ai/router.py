"""Lazy roster routing for live play. Paths in a manifest are relative to its directory."""
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile


CHARACTER_NAMES: dict[int, str] = dict(enumerate((
    "reimu", "marisa", "sakuya", "alice", "patchouli", "youmu", "remilia",
    "yuyuko", "yukari", "suika", "reisen", "aya", "komachi", "iku", "tenshi",
    "sanae", "cirno", "meiling", "utsuho", "suwako",
)))


@dataclass(frozen=True)
class RouteInfo:
    char_id: int
    char_name: str
    checkpoint: Path
    is_specialist: bool
    temperature: float
    btn_temperature: float
    tier: str
    btn_floor: float = 0.0
    guard_gate: float = 0.0
    far_a_floor: float = 0.0


def _inside(root, name):
    if not isinstance(name, str) or not name or Path(name).anchor:
        raise ValueError(f"expected a relative path inside {root}: {name!r}")
    path = (root / name).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"path escapes model directory {root}: {name!r}")
    return path


def _temperature(value):
    if value is not None and (type(value) not in (int, float) or
                              not math.isfinite(value) or value <= 0):
        raise ValueError(f"expected a positive finite temperature, got {value!r}")
    return value


def _unit_gate(name, value):
    if value is not None and (type(value) not in (int, float) or
                              not math.isfinite(value) or not 0.0 <= value < 1.0):
        raise ValueError(f"expected {name} in [0, 1), got {value!r}")
    return value


def _entries(root, manifest):
    """Scan conventional names, then overlay the supplied manifest entries."""
    if not root.is_dir():
        raise FileNotFoundError(f"model directory not found: {root}")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("models", {}), dict):
        raise ValueError("manifest must be an object with a models mapping")
    entries = {}
    for key in (*CHARACTER_NAMES, None):
        name = "fallback.pt" if key is None else f"char_{key}.pt"
        if (root / name).is_file():
            entries[key] = {"checkpoint": name}
    roster_ids = {str(i) for i in CHARACTER_NAMES}
    for key, entry in manifest.get("models", {}).items():
        if key not in roster_ids:
            raise ValueError(f"invalid roster id: {key!r}")
        entries[int(key)] = entry
    if "fallback" in manifest:
        entries[None] = manifest["fallback"]
    for entry in entries.values():
        if not isinstance(entry, dict):
            raise ValueError("expected a model entry with a checkpoint path")
        _inside(root, entry.get("checkpoint"))
        for field in ("temperature", "btn_temperature"):
            _temperature(entry.get(field))
        for field in ("btn_floor", "guard_gate", "far_a_floor"):
            _unit_gate(field, entry.get(field))
    return entries


def write_manifest(model_dir, *, models=None, fallback=None):
    """Write a fresh inventory, overlaying optional per-id entries and fallback metadata."""
    root = Path(model_dir).resolve()
    overrides = {"models": {str(k): v for k, v in (models or {}).items()}}
    if fallback is not None:
        overrides["fallback"] = fallback
    entries = _entries(root, overrides)
    payload = {"models": {str(k): v for k, v in entries.items() if k is not None}}
    if None in entries:
        payload["fallback"] = entries[None]
    target = root / "manifest.json"
    tmp = NamedTemporaryFile(dir=root, mode="w", encoding="utf8", delete=False)
    path = Path(tmp.name)
    try:
        with tmp:
            json.dump(payload, tmp, indent=2)
            tmp.write("\n")
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)
    return target


class RosterRouter:
    """Shared manifest/cache. The current client uses V14RosterRouter below."""
    @staticmethod
    def _read_checkpoint(path):
        from .policy import read_inference_checkpoint
        return read_inference_checkpoint(path)

    def _predictor(self, ck, temp, btn, bf, gg, fa):
        from .policy import checkpoint_feature_version, checkpoint_infer_elo, make_predictor
        fv = checkpoint_feature_version(ck)
        elo = self._elo if self._elo is not None else (checkpoint_infer_elo(ck) if fv >= 8 else 2200.0)
        return make_predictor(ck, elo=elo, temperature=temp, btn_temperature=btn,
                              btn_floor=bf, guard_gate=gg, far_a_floor=fa, **self._options)

    def __init__(self, model_dir, *, elo=None, style=0, temperature=None,
                 btn_temperature=None, greedy=False, use_macro=True, aggression=1.0,
                 btn_floor=None, guard_gate=None, far_a_floor=None):
        self.root = Path(model_dir).resolve()
        self._manifest_stamp = None
        self._stamps = {}   # cache key -> (mtime_ns, size) of the checkpoint the predictor was built from
        self._entries = {}
        self._load_manifest()
        self._elo = None if elo is None else float(elo)
        self._temperature = _temperature(temperature)
        self._btn_temperature = _temperature(btn_temperature)
        self._btn_floor = _unit_gate("btn_floor", btn_floor)
        self._guard_gate = _unit_gate("guard_gate", guard_gate)
        self._far_a_floor = _unit_gate("far_a_floor", far_a_floor)
        aggression = float(aggression)
        if not math.isfinite(aggression) or aggression <= 0:
            raise ValueError("aggression must be positive and finite")
        self._options = dict(style=style, greedy=greedy, use_macro=bool(use_macro), aggression=aggression)
        self._cache = {}  # None is the shared fallback slot, never one copy per fighter.

    @staticmethod
    def _stamp(path):
        try:
            st = Path(path).stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def _load_manifest(self):
        path = _inside(self.root, "manifest.json")
        manifest = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        self._entries = _entries(self.root, manifest)
        self._manifest_stamp = self._stamp(path)

    def _refresh(self, key):
        """Hot reload: called from resolve(), i.e. when a match starts, never per frame. A changed
        manifest re-reads every entry; a changed checkpoint file drops just that predictor. If the
        new file cannot be read yet (still being written), the predictor already in memory stays."""
        if self._stamp(_inside(self.root, "manifest.json")) != self._manifest_stamp:
            try:
                old = dict(self._entries)
                self._load_manifest()
                for k in list(self._cache):
                    if self._entries.get(k) != old.get(k):
                        self._cache.pop(k, None)
                        self._stamps.pop(k, None)
            except (OSError, ValueError) as exc:
                print(f"[router] manifest reload skipped: {exc!r}", flush=True)
        if key in self._cache and key in self._entries:
            cur = self._stamp(_inside(self.root, self._entries[key]["checkpoint"]))
            if cur is not None and cur != self._stamps.get(key):
                self._stale = self._cache.pop(key)

    def prewarm(self, char_ids=None):
        """Eagerly load checkpoints into cache before the 60Hz loop to prevent frame-1 TCP coalescing stalls (P2 #11)."""
        keys = list(self._entries.keys()) if char_ids is None else list(char_ids)
        warmed = []
        for k in keys:
            if k is None:
                if None in self._entries and None not in self._cache:
                    # Resolve via any unmapped character ID to populate the shared fallback slot
                    probe_cid = next((c for c in CHARACTER_NAMES if c not in self._entries), 0)
                    if probe_cid not in self._entries:
                        self.resolve(probe_cid)
                        warmed.append(None)
            elif k in self._entries:
                self.resolve(int(k))
                warmed.append(int(k))
        return warmed

    def resolve(self, char_id):
        key = char_id if char_id in self._entries else None
        name = CHARACTER_NAMES.get(char_id, "unknown")
        self._stale = None
        self._refresh(key)
        key = char_id if char_id in self._entries else None
        if key not in self._entries:
            raise FileNotFoundError(f"no specialist for char={char_id}({name}) "
                                    f"and no fallback in {self.root}")
        if key not in self._cache:
            entry = self._entries[key]
            path = _inside(self.root, entry["checkpoint"])
            stamp = self._stamp(path)
            try:
                ck = self._read_checkpoint(path)
            except Exception as exc:  # noqa: BLE001 - half-written file during a hot swap
                if self._stale is None:
                    raise
                print(f"[router] reload of {path.name} failed ({exc!r}); keeping the loaded model", flush=True)
                self._cache[key] = self._stale
                return self._stale if key is not None else (self._stale[0], replace(self._stale[1], char_id=char_id, char_name=name))
            if self._stale is not None:
                print(f"[router] hot-reloaded {path.name}", flush=True)
            self._stamps[key] = stamp
            advertised = ck.get("config", {}).get("character")
            if key is not None and advertised is not None and advertised != key:
                raise ValueError(f"{path}: checkpoint character {advertised} does not match specialist {key}")
            ppo = "training" in ck or "ppo_v14" in ck.get("config", {})
            # V14 uses the same sampler temperature as single-file inference and the BC release gate.
            is_v14 = ck.get("config", {}).get("feature_version") == 14
            temp = self._temperature or entry.get("temperature") or (1.0 if ppo or is_v14 else 0.6)
            btn = self._btn_temperature or entry.get("btn_temperature") or 1.0
            bf = self._btn_floor if self._btn_floor is not None else float(entry.get("btn_floor", 0.0))
            gg = self._guard_gate if self._guard_gate is not None else float(entry.get("guard_gate", 0.0))
            fa = self._far_a_floor if self._far_a_floor is not None else float(entry.get("far_a_floor", 0.0))
            predict = self._predictor(ck, temp, btn, bf, gg, fa)
            info = RouteInfo(char_id, name, path, key is not None, temp, btn,
                             entry.get("tier", "ppo" if ppo else "bc"), bf, gg, fa)
            self._cache[key] = predict, info
        predict, info = self._cache[key]
        if key is None:
            info = replace(info, char_id=char_id, char_name=name)
        return predict, info


class V14RosterRouter(RosterRouter):
    """Strict V14 dispatch on first load, prewarm, fallback and hot replacement."""
    @staticmethod
    def _read_checkpoint(path):
        import torch
        from .predict_v14 import is_v14
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if not is_v14(ck):
            raise ValueError(f"{path}: V14 roster requires a V14 checkpoint")
        return ck

    def _predictor(self, ck, temp, btn, bf, gg, fa):
        from .predict_v14 import make_predictor_v14
        return make_predictor_v14(ck, temperature=temp, greedy=self._options["greedy"])
