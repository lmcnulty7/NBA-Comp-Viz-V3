"""tools/p8_c1reach_s2i.py: stage 2 of the C1 reach audit, S2-I, Iter-Deformable-DETR (docs/research/P8_c1reach.md
section 14, registered 2026-12-01 with the lead's GO for the weights download after the code check of b057363a; 14.9
and 14.10 are dated amendments made before the probe). Report only: nothing is fitted, tuned or trained. It reuses stage 1's
775 stored frames, inputs and teacher boxes, and S2-C's scoring helpers (tools.p8_c1reach_s2) unchanged.

    B3  <the S2-I venv python> -m tools.p8_c1reach_s2i probe     inside the lock: the spread sample (14.5), timed
    B3  <the S2-I venv python> -m tools.p8_c1reach_s2i detect    inside the lock: every stored frame, after the GO
    C3  python3 -m tools.p8_c1reach_s2i report [--probe]         system python, no lock

The venv steps import nothing from the repository but this file and tools.p8_c1reach_s2's stdlib-and-numpy helpers
(the repository's top-level config.py would shadow the clone's config module). They read V3_P8_ROOT for the reference
root and V3_ITERDETR_HOME for the S2-I folder: src/ (a clone at ITER_COMMIT, kept clean), weights/, and torch_home/
(an empty folder that must stay empty: nothing is downloaded). The compiled MultiScaleDeformableAttention op cannot be
built or run on the Mac CPU (14.3), so install_shim() registers a stand-in module whose forward calls the clone's own
ms_deform_attn_core_pytorch; the clone itself is never edited. The weights' SHA-256, size and pickle globals are set
by the dated amendment 14.9. Every venv record carries runner_commit, the repository's HEAD at run time (ml-review
minor 5, from 2026-12-01 on).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from tools.p8_c1reach_s2 import (SCORE, SENSITIVITIES, THREADS, box_iou, boxes_digest, ref_root, sha256_file,
                                 write_atomic)

P8_NO_GAMES = False
WHO = "tools.p8_c1reach_s2i"
ITER_COMMIT = "15b909e267cd73fa23d6ac17ba0eb6da41a9e22d"         # zyayoung/Iter-Deformable-DETR main, read 2026-12-01
WEIGHTS_NAME = "iter-d-detr.pth"                                 # the README's R-50 aps checkpoint, Drive's file name (14.9)
WEIGHTS_SHA = "6936fddb0d06677b73d54556643e955226f2c0bc2b64e30b70babc70968ff66b"   # 14.9, downloaded 2026-12-01
WEIGHTS_SIZE = 153959023                                         # bytes (14.9)
MODEL_FLAGS = ["--num_queries", "1000", "--with_box_refine", "--aps", "1", "--batch_size", "1", "--device", "cpu"]
VAL_SHORT, VAL_MAX = 800, 1333                                   # lib/datasets/coco.py make_coco_transforms('val')
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
STORE_FLOOR = min(SENSITIVITIES)                                 # boxes stored at score 0.3 or more
SHIM_NAME = "MultiScaleDeformableAttention"
FUNC_MODULE = "ops.functions.ms_deform_attn_func"
DROP_SUFFIXES = ("total_params", "total_ops")                    # 14.4: the profiler keys testing.py ignores
HEAD5_KEYS = tuple(f"{pre}bbox_embed.5.layers.{i}.{w}" for pre in ("", "transformer.decoder.")  # 14.10: the unused
                   for i in range(3) for w in ("weight", "bias"))                                # sixth box head
SAMPLE_SEED = 20261201                                           # 14.5: the spread sample's seed
MIN_HITS = 150                                                   # 14.5: the sample must hold this many r23 hits
CTRL_IOU, CTRL_MIN = 0.5, 0.90                                   # 14.5 part A, the only control gate
NEAR_GATE_FT = 0.3                                               # 14.5: a reference hit this close to 2.5 ft is "near"
EARLY_N = 5                                                      # 14.5: timing projected after this many frames
CAP_PROBE_S, CAP_DETECT_S = 15 * 60, 60 * 60
GO_FRACTION = 0.8                                                # finding 5: the GO needs a projection of at most 48 min
SMOKE_PASSES = 3
SAFE_GLOBALS = ["collections.OrderedDict", "torch.FloatStorage",  # 14.9: scan_globals on the downloaded file; finding 4
                "torch._utils._rebuild_tensor_v2"]               # the checkpoint's pickle globals, registered
                                                                 # by the download amendment from scan_globals
FOOT_SHARE_MARGIN, FOOT_MEDIAN_MARGIN_FT = 0.05, 0.3             # finding 2: the truth-aligned foot check's margins
DUP_NMS_IOU = 0.7                                                # finding 3: the duplicates sensitivity
NAIVE_ATOL = 1e-5                                                # finding 7: check (b')
PAUSED_FOOT = "not measurable at the 2.5 ft gate; paused"
NOT_ROBUST_DUP = "passes, not robust to duplicates: no arm"
BESIDE = {"S2-C": "reports/research/p8_c1reach_stage2_probe.json",
          "status": "S2-C failed at its probe and stopped (P8_c1reach.md 13.11); S2-I is reported beside it, never as its rescue"}
PROBE_REPORT = Path(__file__).resolve().parents[1] / "reports" / "research" / "p8_c1reach_s2i_probe.json"


def iter_home() -> Path:
    return Path(os.environ.get("V3_ITERDETR_HOME") or Path.home() / "Developer" / "nba-v3-worktrees" / "_p8-data"
                / "iterdetr").expanduser().resolve()


# ── shared, stdlib and numpy only ──────────────────────────────────────────────────────────────────────────────────
def sample_probe_frames(frames: list, seed: int = SAMPLE_SEED) -> list:
    """14.5: one frame from every window, drawn with default_rng(seed) over the windows in sorted order, each window's
    frames sorted by frame number. -> the keys "window/frame", in (window, frame) order."""
    by_w = {}
    for x in frames:
        by_w.setdefault(x["window"], []).append(int(x["frame"]))
    rng = np.random.default_rng(seed)
    out = []
    for w in sorted(by_w):
        fs = sorted(set(by_w[w]))
        out.append(f"{w}/{fs[int(rng.integers(len(fs)))]}")
    return out


PARSER_NAMES = {"argparse", "np"}                              # smoke 1(a): 2 * np.pi arrives via `from common import *`


def parser_free_names(fn) -> set:
    """The names get_args_parser loads but neither assigns nor takes from builtins."""
    import builtins
    loads = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    stores = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    stores |= {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
    return loads - stores - set(dir(builtins))


def parser_from_source(text: str):
    """14.2: testing.py's get_args_parser, compiled on its own from the file's text (argparse only), so that importing
    testing.py's other modules (CUDA asserts, pycocotools, the evaluation toolkit) is never needed."""
    tree = ast.parse(text)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_args_parser"]
    if len(fn) != 1:
        raise SystemExit(f"{WHO}: testing.py has {len(fn)} get_args_parser functions")
    free = parser_free_names(fn[0])
    if not free <= PARSER_NAMES:
        raise SystemExit(f"{WHO}: get_args_parser uses names beyond {sorted(PARSER_NAMES)}: {sorted(free - PARSER_NAMES)}")
    mod = ast.Module(body=[ast.Import(names=[ast.alias(name="argparse")]),
                           ast.Import(names=[ast.alias(name="numpy", asname="np")]), fn[0]], type_ignores=[])
    ns = {}
    exec(compile(ast.fix_missing_locations(mod), "testing.py:get_args_parser", "exec"), ns)
    return ns["get_args_parser"]()


def naive_ms_deform_attn(value, shapes, loc, w) -> np.ndarray:
    """Finding 7, check (b'): multi-scale deformable attention written from the CUDA kernel's formula, in float64 and
    loops, sharing no code with the clone. Per level l of size (H, W), a sampling location (x, y) in [0, 1] maps to the
    pixel h = y * H - 0.5, w = x * W - 0.5; the bilinear weights of its four corners apply only to corners inside the
    map (zero padding per corner). value (N, S, M, D) with each level flattened row-major, loc (N, Lq, M, L, P, 2) as
    (x, y), w (N, Lq, M, L, P) -> (N, Lq, M * D)."""
    v = np.asarray(value, np.float64)
    loc = np.asarray(loc, np.float64)
    w = np.asarray(w, np.float64)
    shapes = [(int(h), int(wd)) for h, wd in np.asarray(shapes)]
    N, S, M, D = v.shape
    _, Lq, _, L, P, _ = loc.shape
    starts = np.concatenate([[0], np.cumsum([h * wd for h, wd in shapes])[:-1]])
    out = np.zeros((N, Lq, M, D))
    for n in range(N):
        for q in range(Lq):
            for m in range(M):
                for lv, (H, W) in enumerate(shapes):
                    for pt in range(P):
                        x, y = loc[n, q, m, lv, pt]
                        hi, wi = y * H - 0.5, x * W - 0.5
                        h0, w0 = int(np.floor(hi)), int(np.floor(wi))
                        dh, dw = hi - h0, wi - w0
                        acc = np.zeros(D)
                        for hh, ww, cw in ((h0, w0, (1 - dh) * (1 - dw)), (h0, w0 + 1, (1 - dh) * dw),
                                           (h0 + 1, w0, dh * (1 - dw)), (h0 + 1, w0 + 1, dh * dw)):
                            if 0 <= hh < H and 0 <= ww < W:
                                acc += cw * v[n, starts[lv] + hh * W + ww, m]
                        out[n, q, m] += w[n, q, m, lv, pt] * acc
    return out.reshape(N, Lq, M * D)


def scan_globals(path) -> list:
    """Finding 4: the GLOBAL and STACK_GLOBAL references in a torch checkpoint's pickle, read with pickletools (nothing
    is executed). A zip checkpoint's */data.pkl; a legacy file's first five pickles (magic, protocol, system info, the
    object, the storage keys). -> sorted "module.name"."""
    import io
    import pickletools
    import zipfile
    blobs = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            blobs = [z.read(n) for n in z.namelist() if n.endswith("data.pkl")]
    else:
        with open(path, "rb") as fh:
            for _ in range(5):
                start = fh.tell()
                for op, arg, pos in pickletools.genops(fh):
                    pass
                end = fh.tell()
                fh.seek(start)
                blobs.append(fh.read(end - start))
    found = set()
    str_ops = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"}
    transparent = {"FRAME"}                                  # framing only, no stack effect
    for b in blobs:
        memo, pushes, last = {}, [], None                    # pushes: the values of the stack pushes, None if not a str
        for op, arg, pos in pickletools.genops(io.BytesIO(b)):
            name = op.name
            if name in transparent:
                continue
            if name == "MEMOIZE":                            # every MEMOIZE counts, whatever it memoizes (fix A)
                memo[len(memo)] = last
                continue
            if name in ("PUT", "BINPUT", "LONG_BINPUT"):
                memo[int(arg)] = last
                continue
            if name in ("GLOBAL", "INST"):
                found.add(arg.replace(" ", "."))
                last = None
            elif name in str_ops:
                last = arg if isinstance(arg, str) else arg.decode("latin-1")
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                last = memo.get(int(arg))
            elif name == "STACK_GLOBAL":
                if len(pushes) < 2 or pushes[-1] is None or pushes[-2] is None:
                    raise SystemExit(f"{WHO}: a STACK_GLOBAL whose module and name are not two plain strings")
                found.add(f"{pushes[-2]}.{pushes[-1]}")
                last = None
            else:
                last = None
            pushes.append(last)
    return sorted(found)


def nms_boxes(boxes: list, score: float, iou: float = DUP_NMS_IOU) -> list:
    """Finding 3's sensitivity: greedy NMS on the boxes at score or more, highest score first; a box overlapping a kept
    one at IoU above iou is dropped."""
    cand = sorted([b for b in boxes if b[4] >= score], key=lambda b: -b[4])
    kept = []
    for b in cand:
        if all(box_iou(b, k) <= iou for k in kept):
            kept.append(b)
    return kept


# ── the shim (14.3) ────────────────────────────────────────────────────────────────────────────────────────────────
def install_shim() -> dict:
    """Registers a stand-in for the compiled MultiScaleDeformableAttention module before the clone imports it. Its
    forward calls the clone's own ms_deform_attn_core_pytorch (found in sys.modules at call time) with the same
    tensors, dropping only the level start index and im2col_step, which that function does not take. Backward
    raises: inference only."""
    import types
    if SHIM_NAME in sys.modules:
        raise SystemExit(f"{WHO}: a {SHIM_NAME} module is already imported; the shim would not be the one used")
    m = types.ModuleType(SHIM_NAME)

    def ms_deform_attn_forward(value, value_spatial_shapes, value_level_start_index, sampling_locations,
                               attention_weights, im2col_step):
        f = sys.modules[FUNC_MODULE].ms_deform_attn_core_pytorch
        return f(value, value_spatial_shapes, sampling_locations, attention_weights)

    def ms_deform_attn_backward(*a, **k):
        raise RuntimeError(f"{WHO}: the shim is for inference only; no backward")
    m.ms_deform_attn_forward = ms_deform_attn_forward
    m.ms_deform_attn_backward = ms_deform_attn_backward
    m.S2I_SHIM = True
    sys.modules[SHIM_NAME] = m
    return {"module": SHIM_NAME, "routes_to": f"{FUNC_MODULE}.ms_deform_attn_core_pytorch"}


def shim_check(seed: int = 0) -> dict:
    """14.5's shim gate: on seeded random tensors in the op's shapes, MSDeformAttnFunction.apply through the shim
    equals the clone's ms_deform_attn_core_pytorch called directly, exactly (torch.equal)."""
    import torch
    fm = sys.modules[FUNC_MODULE]
    if not getattr(sys.modules.get(SHIM_NAME), "S2I_SHIM", False):
        raise SystemExit(f"{WHO}: the shim is not the {SHIM_NAME} module in use")
    g = torch.Generator().manual_seed(seed)
    N, M, D, Lq, P = 1, 2, 4, 5, 3
    shapes = torch.tensor([[6, 4], [3, 2]], dtype=torch.long)
    start = torch.cat([shapes.new_zeros(1), (shapes[:, 0] * shapes[:, 1]).cumsum(0)[:-1]])
    S, L = int((shapes[:, 0] * shapes[:, 1]).sum()), len(shapes)
    value = torch.rand(N, S, M, D, generator=g)
    loc = torch.rand(N, Lq, M, L, P, 2, generator=g)
    w = torch.rand(N, Lq, M, L, P, generator=g)
    w = w / w.sum((-1, -2), keepdim=True)
    with torch.no_grad():
        a = fm.MSDeformAttnFunction.apply(value, shapes, start, loc, w, 64)
        b = fm.ms_deform_attn_core_pytorch(value, shapes, loc, w)
    return {"equal": bool(torch.equal(a, b)), "shape": list(a.shape), "seed": seed}


def naive_check(seed: int = 1) -> dict:
    """Finding 7, check (b'): the shim's MSDeformAttnFunction.apply against naive_ms_deform_attn on seeded tensors with
    sampling locations in [-0.2, 1.2], so that zero padding at the borders is exercised; max abs difference at most
    NAIVE_ATOL."""
    import torch
    fm = sys.modules[FUNC_MODULE]
    g = torch.Generator().manual_seed(seed)
    N, M, D, Lq, P = 1, 2, 3, 6, 4
    shapes = torch.tensor([[5, 7], [3, 4]], dtype=torch.long)
    start = torch.cat([shapes.new_zeros(1), (shapes[:, 0] * shapes[:, 1]).cumsum(0)[:-1]])
    S, L = int((shapes[:, 0] * shapes[:, 1]).sum()), len(shapes)
    value = torch.rand(N, S, M, D, generator=g)
    loc = torch.rand(N, Lq, M, L, P, 2, generator=g) * 1.4 - 0.2
    w = torch.rand(N, Lq, M, L, P, generator=g)
    with torch.no_grad():
        a = fm.MSDeformAttnFunction.apply(value, shapes, start, loc, w, 64).numpy()
    b = naive_ms_deform_attn(value.numpy(), shapes.numpy(), loc.numpy(), w.numpy())
    d = float(np.abs(a - b).max())
    return {"max_abs_diff": d, "atol": NAIVE_ATOL, "passes": d <= NAIVE_ATOL, "seed": seed,
            "locations": [-0.2, 1.2]}


# ── the load (14.4) ────────────────────────────────────────────────────────────────────────────────────────────────
def load_checkpoint(path) -> tuple:
    """torch.load(weights_only=True) with no fallback. Two exceptions only, both recorded: argparse.Namespace through
    add_safe_globals, and only when the refusal names it; then the "model" state dict without the keys ending in
    total_params or total_ops. Anything else stops. -> (state dict, record)."""
    import torch
    exceptions = []
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as e:
        if "argparse.Namespace" not in str(e):
            raise SystemExit(f"{WHO}: torch.load with weights_only=True refused ({type(e).__name__}: {str(e)[:300]}); "
                             "stopped, no fallback")
        torch.serialization.add_safe_globals([argparse.Namespace])
        exceptions.append("argparse.Namespace allowed through torch.serialization.add_safe_globals")
        try:
            ck = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception as e2:
            raise SystemExit(f"{WHO}: torch.load still refused after the Namespace exception ({type(e2).__name__}: "
                             f"{str(e2)[:300]}); stopped, no fallback")
    if not isinstance(ck, dict) or "model" not in ck:
        raise SystemExit(f"{WHO}: the checkpoint has no 'model' key")
    sd = ck["model"]
    drop = sorted(k for k in sd if k.endswith(DROP_SUFFIXES))
    if drop:
        exceptions.append(f"{len(drop)} profiler keys ending in total_params or total_ops dropped before the strict load")
    sd = {k: v for k, v in sd.items() if k not in set(drop)}
    return sd, {"method": "torch.load(weights_only=True, map_location=cpu)", "key": "model", "strict": True,
                "exceptions": exceptions, "dropped_keys": drop, "checkpoint_keys": sorted(ck)}


def plan_load(expected, got) -> dict:
    """14.10: the strict load's key check. Missing keys stop; unexpected keys stop unless they are exactly HEAD5_KEYS,
    which are then dropped. -> {missing, unexpected, dropped, ok}."""
    expected, got = set(expected), set(got)
    missing = sorted(expected - got)
    unexpected = sorted(got - expected)
    drop = sorted(unexpected) if set(unexpected) == set(HEAD5_KEYS) else []
    ok = not missing and (not unexpected or bool(drop))
    return {"missing": missing, "unexpected": unexpected, "dropped": drop, "ok": ok}


def strict_load(model, sd: dict, record_path: Path) -> dict:
    """14.10 and the 14.4 gap: the key lists go into the load record before load_state_dict can raise, on success
    too; then the exact drop and a strict load."""
    plan = plan_load(model.state_dict().keys(), sd.keys())
    write_atomic(record_path, json.dumps({"what": "S2-I load record (14.10)", **plan}, indent=1))
    if not plan["ok"]:
        raise SystemExit(f"{WHO}: the strict load's keys do not match (missing {len(plan['missing'])}, unexpected "
                         f"{len(plan['unexpected'])}); recorded in {record_path.name}; stopped")
    model.load_state_dict({k: v for k, v in sd.items() if k not in set(plan["dropped"])}, strict=True)
    return plan


# ── the S2-I venv ──────────────────────────────────────────────────────────────────────────────────────────────────
def _git(src: Path, *a) -> str:
    import subprocess
    return subprocess.run(["git", *a], cwd=src, capture_output=True, text=True, check=True).stdout


def check_clone(home: Path) -> dict:
    """The clone is at ITER_COMMIT with no local change, and torch_home/ is empty (nothing downloaded)."""
    src = home / "src"
    head = _git(src, "rev-parse", "HEAD").strip()
    if head != ITER_COMMIT:
        raise SystemExit(f"{WHO}: the clone is at {head}, not {ITER_COMMIT}")
    if _git(src, "status", "--porcelain").strip():
        raise SystemExit(f"{WHO}: the clone has local changes")
    th = home / "torch_home"
    if not th.is_dir() or any(th.iterdir()):
        raise SystemExit(f"{WHO}: torch_home/ must exist and be empty")
    return {"commit": head}


def check_source(home: Path) -> dict:
    """check_clone, and the weights hash and size as registered."""
    out = check_clone(home)
    if WEIGHTS_SHA is None or WEIGHTS_SIZE is None:
        raise SystemExit(f"{WHO}: WEIGHTS_SHA is not registered yet (a dated amendment after the download)")
    w = home / "weights" / WEIGHTS_NAME
    if sha256_file(w) != WEIGHTS_SHA or w.stat().st_size != WEIGHTS_SIZE:
        raise SystemExit(f"{WHO}: {WEIGHTS_NAME} does not hash or size as registered")
    if SAFE_GLOBALS is None or scan_globals(w) != sorted(SAFE_GLOBALS):
        raise SystemExit(f"{WHO}: the checkpoint's pickle globals are not the registered list (finding 4)")
    return {**out, "safe_globals": sorted(SAFE_GLOBALS), "weights_sha256": WEIGHTS_SHA, "weights_size": WEIGHTS_SIZE, "weights_path": f"weights/{WEIGHTS_NAME}"}


def install_placeholders() -> dict:
    """Smoke 1(b) and 1(c): two stand-ins that raise if ever used.
    - util/misc.py reads float(torchvision.__version__[:3]) < 0.5, True on "0.29.2", and then imports
      torchvision.ops.misc._NewEmptyTensorOp, which no longer exists. The placeholder raises if called; misc uses it
      only for empty-batch interpolation, which this inference never does.
    - detr/backbone.py imports detr.swin_transformer, which imports DropPath, to_2tuple and trunc_normal_ from
      timm.models.layers. Swin is never built for the R-50 checkpoint, so timm is not installed: a stub module whose
      three names raise on use."""
    import types
    import torchvision.ops.misc as tom
    out = {}
    if hasattr(tom, "_NewEmptyTensorOp"):
        raise SystemExit(f"{WHO}: torchvision.ops.misc has _NewEmptyTensorOp; the placeholder is not needed, check why")

    class _NewEmptyTensorOp:
        @staticmethod
        def apply(*a, **k):
            raise RuntimeError(f"{WHO}: _NewEmptyTensorOp placeholder used (empty-batch interpolation)")
    tom._NewEmptyTensorOp = _NewEmptyTensorOp
    out["torchvision.ops.misc._NewEmptyTensorOp"] = "placeholder, raises if called"
    if any(k == "timm" or k.startswith("timm.") for k in sys.modules):
        raise SystemExit(f"{WHO}: timm is already imported; the stub would not be the one used")

    def _raise(*a, **k):
        raise RuntimeError(f"{WHO}: the timm stub was used (only a Swin backbone needs timm)")

    class DropPath:
        def __init__(self, *a, **k):
            _raise()
    pkgs = {n: types.ModuleType(n) for n in ("timm", "timm.models", "timm.models.layers")}
    pkgs["timm.models.layers"].DropPath = DropPath
    pkgs["timm.models.layers"].to_2tuple = _raise
    pkgs["timm.models.layers"].trunc_normal_ = _raise
    for n, m in pkgs.items():
        m.S2I_STUB = True
        sys.modules[n] = m
    out["timm.models.layers"] = "stub: DropPath, to_2tuple, trunc_normal_ raise on use"
    return out


def build_from_clone(home: Path) -> dict:
    """The clone's model, built from testing.py's own argument parser with aps_test.sh's flags on the CPU, with random
    weights: the backbone without ImageNet weights, nothing downloaded. Returns the model and everything the detect step
    and the records need."""
    import importlib.util
    import torch
    if "config" in sys.modules:
        raise SystemExit(f"{WHO}: a config module is already imported; the clone's would be shadowed")
    src = home / "src"
    os.environ["TORCH_HOME"] = str(home / "torch_home")
    for p in (src / "util", src / "lib", src):
        sys.path.insert(0, str(p))
    shim = install_shim()
    stubs = install_placeholders()
    args = parser_from_source((src / "testing.py").read_text()).parse_args(MODEL_FLAGS)
    import detr.backbone as BB
    BB.is_main_process = lambda: False                   # 14.4: pretrained=False, no ImageNet download
    from detr import build_model
    from misc import nested_tensor_from_tensor_list
    from config import config
    spec = importlib.util.spec_from_file_location("iterdetr_transforms", str(src / "lib" / "datasets" / "transforms.py"))
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    files = {k: getattr(sys.modules.get(k), "__file__", None) for k in
             ("config", "misc", "box_ops", "detr.deformable_detr", "detr.deformable_transformer", "detr.backbone",
              "detr.swin_transformer", "detr.ra", "ops.modules.ms_deform_attn", FUNC_MODULE)}
    files["transforms"] = T.__file__
    root = str(src.resolve())
    bad = {k: v for k, v in files.items() if not v or not str(Path(v).resolve()).startswith(root + os.sep)}
    if bad:
        raise SystemExit(f"{WHO}: modules not from the pinned clone: {bad}")
    if not all(getattr(sys.modules.get(n), "S2I_STUB", False) for n in ("timm", "timm.models", "timm.models.layers")):
        raise SystemExit(f"{WHO}: timm is not the stub")
    check = shim_check()
    if not check["equal"]:
        raise SystemExit(f"{WHO}: the shim does not reproduce ms_deform_attn_core_pytorch exactly: {check}")
    check["naive"] = naive_check()
    if not check["naive"]["passes"]:
        raise SystemExit(f"{WHO}: the shim does not match the kernel formula (b'): {check['naive']}")
    torch.set_num_threads(THREADS)
    model, _, post = build_model(args)
    if any((home / "torch_home").iterdir()):
        raise SystemExit(f"{WHO}: something was downloaded into torch_home/ while building the model")
    model.eval()
    tf = T.Compose([T.RandomResize([VAL_SHORT], max_size=VAL_MAX),
                    T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])])
    cfg = {k: getattr(config, k, None) for k in ("score_thr", "floor_thr", "iou_thr", "ign_thr", "watershed", "iter_nums")}
    return {"model": model, "post": post, "tf": tf, "nested": nested_tensor_from_tensor_list, "args": args,
            "files": {k: str(Path(v).resolve().relative_to(src.resolve())) for k, v in files.items()},
            "shim": {**shim, "check": check}, "placeholders": stubs, "config": cfg,
            "rectified_attention": getattr(args, "rectified_attention", None)}


def _versions(b: dict) -> dict:
    import PIL
    import scipy
    import torch
    import torchvision
    return {"torch": torch.__version__, "torchvision": torchvision.__version__, "pillow": PIL.__version__,
            "scipy": scipy.__version__, "numpy": np.__version__, "python": sys.version.split()[0],
            "flags": MODEL_FLAGS, "transform": {"short": VAL_SHORT, "max": VAL_MAX, "mean": MEAN, "std": STD},
            "store_floor": STORE_FLOOR, "shim": b["shim"], "placeholders": b["placeholders"], "config": b["config"],
            "rectified_attention": b["rectified_attention"], "module_files": b["files"]}


def load_detector(home: Path, record_path: Path):
    """build_from_clone, then the registered weights through load_checkpoint and a strict load. -> (detect(png_path)
    -> [[x1, y1, x2, y2, score, "person"]], versions)."""
    import torch
    from PIL import Image
    b = build_from_clone(home)
    model, post, tf = b["model"], b["post"], b["tf"]
    sd, load = load_checkpoint(home / "weights" / WEIGHTS_NAME)
    plan = strict_load(model, sd, record_path)
    load = {**load, "head5_dropped": plan["dropped"], "missing": plan["missing"], "unexpected": plan["unexpected"]}
    if plan["dropped"]:
        load["exceptions"] = load["exceptions"] + [f"{len(plan['dropped'])} keys of the unused sixth box head dropped "
                                                   "before the strict load (14.10)"]
    model.eval()

    def detect(png_path: Path) -> list:
        img = Image.open(png_path).convert("RGB")
        w, h = img.size
        x, _ = tf(img, None)
        with torch.no_grad():
            out = model(b["nested"]([x]))
            res = post["bbox"](out, torch.tensor([[h, w]]))[0]
        keep = res["scores"] >= STORE_FLOOR
        return [[round(float(q[0]), 2), round(float(q[1]), 2), round(float(q[2]), 2), round(float(q[3]), 2),
                 round(float(sc), 5), "person"] for q, sc in zip(res["boxes"][keep].tolist(), res["scores"][keep].tolist())]
    return detect, {**_versions(b), "load": load}


def runner_commit() -> dict:
    """ml-review minor 5: the repository commit the runner ran from, and whether the worktree had local changes."""
    repo = PROBE_REPORT.parents[2]
    return {"head": _git(repo, "rev-parse", "HEAD").strip(),
            "dirty": bool(_git(repo, "status", "--porcelain", "--", "tools", "tests").strip())}


def cmd_smoke(args) -> dict:
    """Step 1 of the design review (2026-12-01): the build through build_from_clone with random weights, no weights
    file and no frame read, and timed forward passes on a random 3 x 750 x 1333 tensor. Inside the lock."""
    import torch
    if os.environ.get("V3_HEAVY_HELD") is None:
        raise SystemExit(f"{WHO}: run inside the heavy-job lock")
    home = iter_home()
    src = check_clone(home)
    t0 = time.time()
    torch.manual_seed(0)
    b = build_from_clone(home)
    t_build = time.time() - t0
    g = torch.Generator().manual_seed(0)
    x = torch.rand(3, 750, 1333, generator=g)
    secs, shapes = [], None
    for _ in range(SMOKE_PASSES):
        t1 = time.time()
        with torch.no_grad():
            out = b["model"](b["nested"]([x]))
            res = b["post"]["bbox"](out, torch.tensor([[720, 1280]]))[0]
        secs.append(time.time() - t1)
        shapes = {"pred_logits": list(out["pred_logits"].shape), "pred_boxes": list(out["pred_boxes"].shape),
                  "post_boxes": list(res["boxes"].shape)}
    if _git(home / "src", "status", "--porcelain").strip():
        raise SystemExit(f"{WHO}: the clone changed during the smoke")
    per = float(np.median(secs))
    out = {"what": "P8 C1 reach S2-I build smoke (design review step 1): random weights, a random 3 x 750 x 1333 "
                   "tensor, no weights file and no frame read", "runner_commit": runner_commit(), "source": src,
           "versions": _versions(b),
           "threads": THREADS, "device": "cpu", "seconds_build": round(t_build, 1),
           "seconds_per_pass": [round(v, 2) for v in secs], "median_s": round(per, 2),
           "budget_s_per_frame": round(CAP_DETECT_S / 775, 2), "go_budget_s_per_frame": round(GO_FRACTION * CAP_DETECT_S / 775, 2),
           "projected_775_minutes": round(per * 775 / 60, 1), "shapes": shapes, "torch_home_empty": True,
           "clone_clean_after": True,
           "caveat": "random weights: the aps stage keeps queries by score (config.score_thr), so a trained model's time "
                     "may differ; the probe measures it"}
    write_atomic(home / "smoke.json", json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("seconds_build", "seconds_per_pass", "median_s", "projected_775_minutes",
                                          "shapes")}))
    return out


def _venv_common(probe: bool) -> tuple:
    if os.environ.get("V3_HEAVY_HELD") is None:
        raise SystemExit(f"{WHO}: run inside the heavy-job lock")
    out_d = ref_root() / "c1reach"
    inp = json.loads((out_d / "inputs.json").read_text())
    keys = set(sample_probe_frames(inp["frames"])) if probe else None
    frames = [x for x in inp["frames"] if keys is None or f"{x['window']}/{x['frame']}" in keys]
    bad = [f"{x['window']}/{x['frame']}" for x in frames if sha256_file(out_d / x["png"]) != x["sha256"]]
    if bad:
        raise SystemExit(f"{WHO}: {len(bad)} stage 1 frames do not hash as written, first {bad[:3]}")
    home = iter_home()
    return out_d, inp, frames, home, check_source(home)


def gate_probe_passed(out_d: Path) -> dict:
    """Finding 6: detect only after a probe record whose report passed, with the same boxes."""
    if not PROBE_REPORT.exists():
        raise SystemExit(f"{WHO}: no probe report; detect needs a passed probe")
    rep_ = json.loads(PROBE_REPORT.read_text())
    rec = json.loads((out_d / "iterdetr_probe.json").read_text())
    if rep_.get("passes") is not True:
        raise SystemExit(f"{WHO}: the probe report does not pass; S2-I stopped")
    if (((rep_.get("checks") or {}).get("timing") or {}).get("go_eligible")) is not True:
        raise SystemExit(f"{WHO}: the probe's projection is over {GO_FRACTION:.0%} of the cap; no full run (fix B)")
    if rep_.get("boxes_sha256") != rec["boxes_sha256"] or boxes_digest(rec["boxes"]) != rec["boxes_sha256"]:
        raise SystemExit(f"{WHO}: the probe report's boxes_sha256 does not match the stored probe boxes")
    return rec


def probe_ran_before() -> list:
    """Fix C: where a probe has already left a trace: the stored record, the report file, or the report in git
    history (any branch)."""
    seen = []
    if (ref_root() / "c1reach" / "iterdetr_probe.json").exists():
        seen.append("the stored probe record")
    if PROBE_REPORT.exists():
        seen.append("the probe report file")
    repo = PROBE_REPORT.parents[2]
    if _git(repo, "log", "--all", "--format=%H", "--", str(PROBE_REPORT.relative_to(repo))).strip():
        seen.append("the probe report in git history")
    return seen


def cmd_run(args, probe: bool) -> dict:
    if probe and probe_ran_before():
        raise SystemExit(f"{WHO}: the probe runs once (finding 6, fix C); found {probe_ran_before()}")
    probe_rec = None if probe else gate_probe_passed(ref_root() / "c1reach")   # finding 6 and fix B, before any load
    out_d, inp, frames, home, src = _venv_common(probe)
    t0 = time.time()
    detect, versions = load_detector(home, out_d / ("iterdetr_probe_load.json" if probe else "iterdetr_load.json"))
    t_load = time.time() - t0
    cap = CAP_PROBE_S if probe else CAP_DETECT_S
    boxes, secs, stopped = {}, [], None
    for x in frames:
        if time.time() - t0 > cap:
            if not probe:
                raise SystemExit(f"{WHO}: past the {cap // 60}-minute cap; nothing is recorded")
            stopped = f"past the {cap // 60}-minute probe cap"            # finding 5: a timing-fail record
            break
        t1 = time.time()
        key = f"{x['window']}/{x['frame']}"
        boxes[key] = detect(out_d / x["png"])
        secs.append(time.time() - t1)
        if probe_rec is not None and key in probe_rec["boxes"] and boxes[key] != probe_rec["boxes"][key]:
            raise SystemExit(f"{WHO}: {key} does not reproduce the probe's boxes; stopped")
        if probe and len(secs) == EARLY_N and np.mean(secs) * len(inp["frames"]) + t_load > CAP_DETECT_S:
            stopped = f"the projection after {EARLY_N} frames is over {CAP_DETECT_S // 60} lock minutes"
            break
    if _git(home / "src", "status", "--porcelain").strip():
        raise SystemExit(f"{WHO}: the clone changed during the run")
    per = float(np.mean(secs)) if secs else None
    out = {"what": f"P8 C1 reach stage 2 (S2-I, Iter-Deformable-DETR), {'the probe' if probe else 'every stored frame'}",
           "inputs_head": inp["head"], "runner_commit": runner_commit(), "source": src, "versions": versions,
           "threads": THREADS, "device": "cpu", "sample_seed": SAMPLE_SEED if probe else None, "frames_planned": len(frames), "frames": len(boxes),
           "stopped_on_time": stopped, "seconds_load": round(t_load, 1),
           "seconds_per_frame": round(per, 3) if per else None,
           "projected_full_s": round(per * len(inp["frames"]) + t_load, 0) if per else None,
           "boxes_per_frame": [len(v) for v in boxes.values()], "boxes": boxes, "boxes_sha256": boxes_digest(boxes),
           "probe_reproduced": None if probe else sorted(k for k in boxes if k in probe_rec["boxes"]),
           "clone_clean_after": True, "beside": BESIDE, "seconds": round(time.time() - t0, 1)}
    write_atomic(out_d / ("iterdetr_probe.json" if probe else "iterdetr.json"), json.dumps(out))
    print(json.dumps({k: out[k] for k in ("frames", "stopped_on_time", "seconds_per_frame", "projected_full_s")}))
    return out


# ── the report (system python) ─────────────────────────────────────────────────────────────────────────────────────
def control_a(frame: dict, boxes: list, score: float, conf_floor=None) -> dict:
    """14.5 part A, box level and free of the foot gate: of r23's in-frame hits (one to one at 2.5 ft, as 13.9), those
    whose r23 box has a court-kept box at score or more with IoU CTRL_IOU or more against it. Also each hit's margin
    to the 2.5 ft gate (2.5 minus r23's foot distance to the player)."""
    from sportvu.eval import MISS_FT
    from tools import p8_c1reach as C
    from tools.p8_one2one import assign_1to1
    from tools.p8_recallcause import feet_of
    sv = np.asarray(frame["sv"], np.float64)
    Ht = np.asarray(frame["Ht"], np.float64)
    inside = np.asarray(frame["inside"], bool)
    post = frame["r23_post"]
    pairs = assign_1to1(feet_of(post, Ht), sv, np.zeros(len(post), bool), MISS_FT)
    cb = [b for b in boxes if b[4] >= score]
    cb = [b for b, k in zip(cb, C.court_keep(feet_of(cb, Ht))) if k] if cb else []
    hits = [(j, bi, d) for j, (bi, d) in pairs.items() if inside[j]]
    found = [any(box_iou(post[bi], b) >= CTRL_IOU for b in cb) for j, bi, d in hits]
    return {"hits": len(hits), "found": int(sum(found)), "margins": [round(MISS_FT - d, 3) for j, bi, d in hits]}


def _best_foot(post_box, boxes, Ht, sv_j):
    """The court-kept box with the highest IoU (CTRL_IOU or more) on r23's box -> its foot's distance to the player,
    or None."""
    from tools import p8_c1reach as C
    from tools.p8_recallcause import feet_of
    if not boxes:
        return None
    feet = feet_of(boxes, Ht)
    keep = C.court_keep(feet)
    best, bi = CTRL_IOU, None
    for k, b in enumerate(boxes):
        iou = box_iou(post_box, b)
        if keep[k] and iou >= best:
            best, bi = iou, k
    return None if bi is None else float(np.hypot(*(feet[bi] - sv_j)))


def foot_pairs(frame: dict, s_boxes: list, t_boxes: list) -> list:
    """Finding 2: on each r23 in-frame hit that both S2-I (score 0.5) and the held teacher (its 0.1471) find at box level,
    (S2-I's foot distance to SportVU, the teacher's), each from its best-IoU court-kept box on r23's box."""
    from sportvu.eval import MISS_FT
    from tools import p8_c1reach as C
    from tools.p8_one2one import assign_1to1
    from tools.p8_recallcause import feet_of
    sv = np.asarray(frame["sv"], np.float64)
    Ht = np.asarray(frame["Ht"], np.float64)
    inside = np.asarray(frame["inside"], bool)
    post = frame["r23_post"]
    pairs = assign_1to1(feet_of(post, Ht), sv, np.zeros(len(post), bool), MISS_FT)
    sb = [b for b in s_boxes if b[4] >= SCORE]
    tb = [b for b in t_boxes if b[4] >= C.TEACHER_CONF]
    out = []
    for j, (bi, _) in pairs.items():
        if not inside[j]:
            continue
        ds, dt = _best_foot(post[bi], sb, Ht, sv[j]), _best_foot(post[bi], tb, Ht, sv[j])
        if ds is not None and dt is not None:
            out.append((ds, dt))
    return out


def foot_check(pairs: list) -> dict:
    """Finding 2's truth-aligned foot check, margins set before any S2-I number: flagged when S2-I's share within
    2.5 ft is lower than the teacher's by more than FOOT_SHARE_MARGIN, or its median distance larger by more than
    FOOT_MEDIAN_MARGIN_FT. A flag can turn a kill or short of the bar into PAUSED_FOOT; it never creates a pass."""
    from sportvu.eval import MISS_FT
    if not pairs:
        return {"hits": 0, "flag": None}
    a = np.asarray(pairs, np.float64)
    sh_s, sh_t = float((a[:, 0] <= MISS_FT).mean()), float((a[:, 1] <= MISS_FT).mean())
    md_s, md_t = float(np.median(a[:, 0])), float(np.median(a[:, 1]))
    return {"hits": len(a), "share_within_2.5_s2i": round(sh_s, 4), "share_within_2.5_teacher": round(sh_t, 4),
            "median_ft_s2i": round(md_s, 3), "median_ft_teacher": round(md_t, 3),
            "flag": bool(sh_t - sh_s > FOOT_SHARE_MARGIN or md_s - md_t > FOOT_MEDIAN_MARGIN_FT)}


def dup_increments(frame: dict, t_boxes: list, s_boxes: list, score: float) -> tuple:
    """Finding 3: of the headline and apart increment reaches on one frame, how many come from an S2-I union box that
    overlaps, at IoU 0.5 or more, another union box assigned to a different player. -> (increments, such)."""
    from sportvu.eval import MISS_FT
    from tools import p8_c1reach as C
    from tools import p8_c1reach_s2 as S2
    from tools.p8_one2one import assign_1to1
    from tools.p8_recallcause import feet_of
    sv = np.asarray(frame["sv"], np.float64)
    Ht = np.asarray(frame["Ht"], np.float64)
    tb = [b for b in t_boxes if b[4] >= C.TEACHER_CONF]
    cb = [b for b in s_boxes if b[4] >= score]
    ub = S2.union_boxes(tb, cb)
    feet = feet_of(ub, Ht)
    keep = np.where(C.court_keep(feet))[0] if len(ub) else np.zeros(0, int)
    pairs = assign_1to1(feet[keep], sv, np.zeros(len(keep), bool), MISS_FT) if len(keep) else {}
    owner = {int(keep[bi]): j for j, (bi, _) in pairs.items()}
    box_of = {j: int(keep[bi]) for j, (bi, _) in pairs.items()}
    st = S2.increment_marks(frame, t_boxes, s_boxes, score)
    inc = [m["player"] for m in st["misses"] if m["increment"] and m["subclass"] in S2.HEADLINE + S2.APART]
    such = 0
    for j in inc:
        k = box_of.get(j)
        if k is None or k < len(tb):
            continue
        if any(o != k and owner[o] != j and box_iou(ub[k], ub[o]) >= CTRL_IOU for o in owner):
            such += 1
    return len(inc), such


def final_action(main_reading: dict, nms_reading: dict, foot: dict) -> dict:
    """Findings 2 and 3 on 13.8's reading: a flagged foot check turns a kill or short of the bar into PAUSED_FOOT; a
    pass that is not a pass after NMS at DUP_NMS_IOU reads NOT_ROBUST_DUP, with no arm. Neither creates a pass."""
    def is_pass(a):
        return a.startswith("a training-arm design") or a.startswith("passes, not robust to the transfer residual")
    a0 = main_reading["action"]
    a = a0
    if foot.get("flag") and a.startswith(("kill", "short of the bar")):
        a = PAUSED_FOOT
    if is_pass(a) and not is_pass(nms_reading["action"]):
        a = NOT_ROBUST_DUP
    return {"action": a, "before_checks": a0, "foot_check_flag": foot.get("flag"), "nms_action": nms_reading["action"]}


def cmd_report(args) -> dict:
    from tools import p8_c1reach as C
    from tools import p8_c1reach_s2 as S2
    from tools import p8_rebaseline as RB
    from tools.p8_common import REPO, atomic_write
    from tools.research_testset import refuse_cv_test
    from export.schemas import find_private
    if args.smoke:                                   # design review step 1: the smoke record, copied with the checks
        text = (iter_home() / "smoke.json").read_text()
        if find_private(text):
            raise SystemExit(f"{WHO}: the smoke record holds private data")
        name = "p8_c1reach_s2i_smoke.json"
        atomic_write(REPO / "reports" / "research" / name, text)
        return json.loads(text)
    r = RB.roots()
    out_d = r["ref"] / "c1reach"
    inp = json.loads((out_d / "inputs.json").read_text())
    tea = json.loads((out_d / "teacher.json").read_text())
    rec = json.loads((out_d / ("iterdetr_probe.json" if args.probe else "iterdetr.json")).read_text())
    if tea["inputs_head"] != inp["head"] or rec["inputs_head"] != inp["head"]:
        raise SystemExit(f"{WHO}: the teacher's or S2-I's record does not belong to stage 1's inputs")
    if boxes_digest(rec["boxes"]) != rec["boxes_sha256"]:
        raise SystemExit(f"{WHO}: S2-I's boxes do not hash as recorded")
    refuse_cv_test(sorted(inp["per_window"]), WHO)
    C.allowed(sorted(inp["per_window"]))
    frames = [x for x in inp["frames"] if f"{x['window']}/{x['frame']}" in rec["boxes"]]

    def controls(frames_, probe: bool):
        a = {"hits": 0, "found": 0, "margins": []}
        ta = {"hits": 0, "found": 0}
        fp = []
        cost = {k: {"boxes": 0, "ghosts": 0, "duplicates": 0} for k in ("s2i", "teacher")}
        nb = {"before_court": 0, "after_court": 0}
        foot = foot_t = 0
        per_w = {}
        for x in frames_:
            key = f"{x['window']}/{x['frame']}"
            if probe:                                # 13.11 minor 7: the probe computes no C1 reach, even in memory
                x = {**x, "c1": [], "r23_low": []}
            ca = control_a(x, rec["boxes"][key], SCORE)
            ct = control_a(x, tea["boxes"][key], C.TEACHER_CONF)
            st = S2.increment_marks(x, tea["boxes"][key], rec["boxes"][key], SCORE)
            if st["hits"] != ca["hits"]:
                raise SystemExit(f"{WHO}: {key}: part A and 13.9 count different r23 hits")
            a["hits"] += ca["hits"]; a["found"] += ca["found"]; a["margins"] += ca["margins"]
            ta["hits"] += ct["hits"]; ta["found"] += ct["found"]
            foot += st["hits_reached_crowd"]; foot_t += C.frame_stats(x, tea["boxes"][key])["hits_reached"]
            fp += foot_pairs(x, rec["boxes"][key], tea["boxes"][key])
            for k, kk in (("s2i", "crowd"), ("teacher", "teacher")):
                for f in ("boxes", "ghosts", "duplicates"):
                    cost[k][f] += st["cost"][kk][f]
            nb["before_court"] += st["crowd_boxes_before_court"]; nb["after_court"] += st["crowd_boxes_after_court"]
            pw = per_w.setdefault(x["window"], [0, 0])
            pw[0] += ca["hits"]; pw[1] += ca["found"]
        h = a["hits"]
        rng = np.random.default_rng(C.BOOT_SEED)
        ws = sorted(w for w in per_w if per_w[w][0])
        reps = []
        for _ in range(C.BOOT_N if ws else 0):
            pick = [per_w[ws[i]] for i in rng.integers(0, len(ws), len(ws))]
            reps.append(sum(p[1] for p in pick) / max(1, sum(p[0] for p in pick)))
        m = np.asarray(a["margins"]) if a["margins"] else np.zeros(0)
        return {"part_A": {"r23_hits": h, "found": a["found"], "share": a["found"] / h if h else None,
                           "window_interval": [round(float(np.quantile(reps, 0.025)), 4),
                                               round(float(np.quantile(reps, 0.975)), 4)] if reps else None,
                           "passes": bool(h) and a["found"] / h >= CTRL_MIN},
                "foot_check": foot_check(fp),
                "per_frame": {"frames": len(frames_),
                              "s2i_boxes_before_court": nb["before_court"] / max(1, len(frames_)),
                              **{f"{k}_{f}": cost[k][f] / max(1, len(frames_)) for k in cost for f in cost[k]}},
                "reported": {"foot_gate_reach": foot / h if h else None,
                             "foot_gate_reach_held_teacher": foot_t / h if h else None,
                             "part_A_held_teacher": ta["found"] / ta["hits"] if ta["hits"] else None,
                             "would_pass_13_9": bool(h) and foot / h >= C.POS_CTRL_MIN,
                             "gate_margin_ft": {"share_within_0.3": float((m < NEAR_GATE_FT).mean()) if len(m) else None,
                                                "quantiles_10_50_90": [round(float(q), 3) for q in
                                                                       np.quantile(m, [0.1, 0.5, 0.9])] if len(m) else None}}}
    if args.probe:
        ctl = controls(frames, True)
        n = len(frames)
        timing_ok = rec["stopped_on_time"] is None and rec["projected_full_s"] is not None \
            and rec["projected_full_s"] <= CAP_DETECT_S
        sample_ok = rec["frames"] == len(sample_probe_frames(inp["frames"])) and \
            sorted(rec["boxes"]) == sorted(sample_probe_frames(inp["frames"]))
        v = rec["versions"]
        checks = {"part_A": ctl["part_A"], "reported": ctl["reported"],
                  "sample": {"frames": n, "windows": len({x["window"] for x in frames}),
                             "games": sorted({x["game"] for x in frames}), "complete": sample_ok,
                             "enough_hits": ctl["part_A"]["r23_hits"] >= MIN_HITS},
                  "timing": {"stopped_on_time": rec["stopped_on_time"], "seconds_per_frame": rec["seconds_per_frame"],
                             "projected_minutes": round(rec["projected_full_s"] / 60, 1) if rec["projected_full_s"] else None,
                             "passes": timing_ok,
                             "go_eligible": bool(timing_ok and rec["projected_full_s"] <= GO_FRACTION * CAP_DETECT_S)},
                  "foot_check_reported": ctl["foot_check"],
                  "per_frame_reported": ctl["per_frame"],
                  "every_frame_has_boxes": bool(rec["boxes_per_frame"]) and all(k > 0 for k in rec["boxes_per_frame"]),
                  "shim": v["shim"]["check"]["equal"], "shim_naive": v["shim"]["check"]["naive"]["passes"],
                  "clone_clean_after": rec["clone_clean_after"],
                  "load_exceptions": v["load"]["exceptions"]}
        out = {"what": "P8 C1 reach stage 2 probe (S2-I, Iter-Deformable-DETR); checks and timing, reach not scored",
               "beside": BESIDE, "source": rec["source"], "versions": v, "boxes_sha256": rec["boxes_sha256"],
               "load_record": json.loads((out_d / "iterdetr_probe_load.json").read_text()),   # 14.10, committed here
               "checks": checks}
        out["passes"] = bool(timing_ok and sample_ok and checks["sample"]["enough_hits"] and ctl["part_A"]["passes"]
                             and checks["every_frame_has_boxes"] and checks["shim"] and checks["shim_naive"]
                             and checks["clone_clean_after"])
        name = "p8_c1reach_s2i_probe.json"
    else:
        if rec["frames"] != len(inp["frames"]) or not rec.get("probe_reproduced"):
            raise SystemExit(f"{WHO}: S2-I's full run is incomplete or did not reproduce the probe")
        from tools.p8_e1b_bound import TKEYS
        from tools import p8_recallcause as RC
        d202 = {g: RC.read_json(r["ref"] / "rebaseline" / f"score__{g}__current.json") for g in C.ALLOWED}
        n_in = {g: sum(w["in_frame"] for w in d202[g]["windows"].values()) for g in C.ALLOWED}
        e1 = C.e1_per_window(r["ws"])
        e1b = json.loads((REPO / "reports" / "research" / "p8_e1b_transfer.json").read_text())
        for g in C.ALLOWED:
            if {t: sum(e1[k][t] for k in e1 if k.startswith(g + "/")) for t in TKEYS} != e1b["counts"][g]:
                raise SystemExit(f"{WHO}: E1's per-window counts do not reproduce E1b's record on {g}")
        e1_keys = {g: sorted(k for k in e1 if k.startswith(g + "/")) for g in C.ALLOWED}
        f_point = {g: C.e1_fractions(e1, e1_keys[g]) for g in C.ALLOWED}
        ub = C.union_baseline(e1b["rates"]["gsw_cha_2016"]["C"])
        refs = S2.referees_for(inp, r["ref"])
        ctl = controls(frames, False)                # 14.5: part A over every frame is the full run's control gate
        main = S2.increment_table(inp, tea, rec, SCORE, None, e1, e1_keys, f_point, n_in, True)
        main["foot_gate_control_reported"] = main.pop("positive_control")
        main["control"] = ctl
        rec_nms = {**rec, "boxes": {k: nms_boxes(v, SCORE) for k, v in rec["boxes"].items()}}
        nms_t = S2.increment_table(inp, tea, rec_nms, SCORE, None, e1, e1_keys, f_point, n_in, True)

        def read(t):
            return S2.reading(t["headline_increment"]["gsw_cha_2016"], t["headline_increment"]["pooled"]["point"],
                              t["ghost_ok"], round(ub["gap"], 4))
        if ctl["part_A"]["passes"]:
            main["reading_13_8"] = read(main)
            nms_t["reading_13_8"] = read(nms_t)
            main["reading"] = final_action(main["reading_13_8"], nms_t["reading_13_8"], ctl["foot_check"])
        else:
            main["reading"] = {"action": "part A fails; nothing is read"}
        di = [dup_increments(x, tea["boxes"][f"{x['window']}/{x['frame']}"], rec["boxes"][f"{x['window']}/{x['frame']}"],
                             SCORE) for x in inp["frames"]]
        main["increments_on_overlapping_boxes"] = {"increments": sum(a for a, b in di), "such": sum(b for a, b in di)}
        sens = {"nms_0.7": nms_t,
                "referee_mask_0.5": S2.increment_table(inp, tea, rec, SCORE, refs, e1, e1_keys, f_point, n_in, True)}
        for sc in SENSITIVITIES:                     # reported only; they cannot rescue a failed 0.5 (13.8)
            sens[f"score_{sc}"] = S2.increment_table(inp, tea, rec, sc, None, e1, e1_keys, f_point, n_in, False)
        out = {"what": "P8 C1 reach stage 2 (S2-I, Iter-Deformable-DETR; docs/research/P8_c1reach.md section 14); "
                       "report only; reported beside S2-C, never as its rescue", "beside": BESIDE,
               "inputs_head": inp["head"],
               "source": rec["source"], "versions": rec["versions"], "frames": rec["frames"], "seconds": rec["seconds"],
               "detect": {"seconds_per_frame": rec["seconds_per_frame"], "projected_full_s": rec["projected_full_s"],
                          "seconds_load": rec["seconds_load"], "boxes_sha256": rec["boxes_sha256"],
                          "probe_reproduced": len(rec["probe_reproduced"]),
                          "from": "the stored detect record c1reach/iterdetr.json (minor 3)",
                          **({"runner_commit": rec["runner_commit"]} if "runner_commit" in rec else {})},
               "score": SCORE, "main": main, "sensitivities": sens,
               "union_baseline": {k: round(v, 5) for k, v in ub.items()},
               "bars": {"registered": S2.bars(round(ub["gap"], 4)), "sensitivity": S2.bars(S2.LARGER_GAP)},
               "fractions": f_point, "in_frame": n_in}
        name = "p8_c1reach_s2i.json"
    text = json.dumps(out, indent=1, default=float)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(REPO / "reports" / "research" / name, text)
    print(json.dumps(out.get("checks") or out["main"]["reading"], indent=1, default=float))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog=WHO)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    sub.add_parser("probe")
    sub.add_parser("detect")
    rp = sub.add_parser("report")
    rp.add_argument("--probe", action="store_true")
    rp.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "smoke":
        cmd_smoke(args)
    elif args.cmd == "probe":
        cmd_run(args, True)
    elif args.cmd == "detect":
        cmd_run(args, False)
    else:
        cmd_report(args)


if __name__ == "__main__":
    main()
