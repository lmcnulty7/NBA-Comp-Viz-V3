"""tools/p8_c1reach_s2i.py (P8_c1reach.md section 14, a draft): the sampler, part A, the shim and the load rules."""

import argparse
import json
import ast
import inspect
import sys

import numpy as np
import pytest

from tools import p8_c1reach_s2i as S2I


def _box(x, y, s=0.9):
    return [x - 1.0, y - 6.0, x + 1.0, y, s, 0]


def test_sample_covers_every_window_and_is_fixed():
    frames = [{"window": f"gsw_{g}_s00_w{w:02d}", "frame": str(f)} for g in ("bkn_2015", "cha_2016")
              for w in range(7) for f in range(10 * w, 10 * w + 1 + w)]
    a = S2I.sample_probe_frames(frames)
    assert a == S2I.sample_probe_frames(list(reversed(frames)))          # order of the input does not matter
    assert len(a) == 14 and len({k.split("/")[0] for k in a}) == 14     # one frame from every window
    assert a == sorted(a, key=lambda k: (k.split("/")[0], int(k.split("/")[1])))
    assert S2I.sample_probe_frames(frames, seed=1) != a                  # the seed is what fixes it
    assert S2I.SAMPLE_SEED == 20261201


def test_control_a_is_box_level():
    sv = [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]] + [[60.0 + 3 * k, 45.0] for k in range(7)]
    fr = {"sv": sv, "Ht": np.eye(3).tolist(), "inside": [True] * 10,
          "r23_post": [_box(10.0, 12.3), _box(20.0, 20.0), _box(30.0, 30.0)]}
    boxes = [[*_box(10.0, 13.0)[:4], 0.9, "p"],    # IoU 0.79 with r23's box, foot 3 ft from the player: found
             [*_box(20.0, 23.5)[:4], 0.9, "p"],    # IoU 0.26: not found
             [*_box(30.0, 30.0)[:4], 0.4, "p"]]    # below the score: not found
    a = S2I.control_a(fr, boxes, 0.5)
    assert (a["hits"], a["found"]) == (3, 1)
    assert a["margins"] == [0.2, 2.5, 2.5]                               # r23's first hit sits 0.2 ft inside the gate
    off = [[*_box(10.0, 54.0)[:4], 0.9, "p"]]                            # same box shape, but off the court plus 3 ft
    fr2 = {**fr, "r23_post": [_box(10.0, 54.0)], "sv": [[10.0, 52.0]] + sv[1:]}
    assert S2I.control_a(fr2, off, 0.5)["found"] == 0


def test_parser_from_source_runs_get_args_parser_alone():
    text = ("import torch\nfrom common import *\nassert False, 'never imported'\n"
            "def get_args_parser():\n    parser = argparse.ArgumentParser('x', add_help=False)\n"
            "    parser.add_argument('--num_queries', default=200, type=int)\n"
            "    parser.add_argument('--with_box_refine', default=False, action='store_true')\n"
            "    parser.add_argument('--aps', default=0, type=int)\n"
            "    parser.add_argument('--batch_size', default=2, type=int)\n"
            "    parser.add_argument('--device', default='cuda')\n    return parser\n")
    a = S2I.parser_from_source(text).parse_args(S2I.MODEL_FLAGS)
    assert (a.num_queries, a.with_box_refine, a.aps, a.batch_size, a.device) == (1000, True, 1, 1, "cpu")


@pytest.fixture
def fake_upstream(tmp_path, monkeypatch):
    """A package shaped like the clone's lib/ops: a functions module that imports the compiled op at module level and
    holds a pure function. The fake function is order-sensitive, so a mis-routed argument would change its output."""
    f = tmp_path / "ops" / "functions"
    f.mkdir(parents=True)
    (tmp_path / "ops" / "__init__.py").write_text("")
    (f / "__init__.py").write_text("from .ms_deform_attn_func import MSDeformAttnFunction\n")
    (f / "ms_deform_attn_func.py").write_text(
        "import torch\nfrom torch.autograd import Function\nimport MultiScaleDeformableAttention as MSDA\n\n"
        "class MSDeformAttnFunction(Function):\n    @staticmethod\n"
        "    def forward(ctx, value, value_spatial_shapes, value_level_start_index, sampling_locations, "
        "attention_weights, im2col_step):\n"
        "        return MSDA.ms_deform_attn_forward(value, value_spatial_shapes, value_level_start_index, "
        "sampling_locations, attention_weights, im2col_step)\n\n"
        "def ms_deform_attn_core_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights):\n"
        "    N, S, M, D = value.shape\n    Lq = sampling_locations.shape[1]\n"
        "    t = value.sum() + 10 * value_spatial_shapes.sum() + 100 * sampling_locations.sum() "
        "+ 1000 * attention_weights.sum()\n"
        "    return t * torch.ones(N, Lq, M * D)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "ops" or k.startswith("ops.")
             or k == S2I.SHIM_NAME}
    yield
    for k in [k for k in sys.modules if k == "ops" or k.startswith("ops.") or k == S2I.SHIM_NAME]:
        sys.modules.pop(k)
    sys.modules.update(saved)


def test_shim_routes_to_the_pure_function(fake_upstream):
    pytest.importorskip("torch")
    info = S2I.install_shim()
    import ops.functions  # noqa: F401  (the clone's import path, through the shim)
    assert info["routes_to"].endswith("ms_deform_attn_core_pytorch")
    c = S2I.shim_check()
    assert c["equal"] and c["shape"] == [1, 5, 8]
    with pytest.raises(RuntimeError):
        sys.modules[S2I.SHIM_NAME].ms_deform_attn_backward()
    with pytest.raises(SystemExit):                                     # never installed twice
        S2I.install_shim()


def test_shim_check_catches_a_wrong_route(fake_upstream):
    pytest.importorskip("torch")
    S2I.install_shim()
    import ops.functions  # noqa: F401
    sys.modules[S2I.SHIM_NAME].ms_deform_attn_forward = (
        lambda v, s, st, loc, w, step: sys.modules[S2I.FUNC_MODULE].ms_deform_attn_core_pytorch(v, s, w, loc))
    assert not S2I.shim_check()["equal"]


class _Other:
    pass


def test_load_exceptions_are_narrow(tmp_path):
    torch = pytest.importorskip("torch")
    p = tmp_path / "ck.pth"
    torch.save({"model": {"a.weight": torch.ones(2), "a.total_ops": torch.zeros(1), "b.total_params": torch.zeros(1)},
                "args": argparse.Namespace(num_queries=1000), "epoch": 49}, p)
    sd, rec = S2I.load_checkpoint(p)
    assert sorted(sd) == ["a.weight"] and rec["dropped_keys"] == ["a.total_ops", "b.total_params"]
    assert len(rec["exceptions"]) == 2 and rec["strict"]
    q = tmp_path / "other.pth"
    torch.save({"model": {"a.weight": torch.ones(2)}, "extra": _Other()}, q)
    with pytest.raises(SystemExit):                                     # any other class is a hard stop
        S2I.load_checkpoint(q)


def test_venv_steps_import_only_this_file_and_s2_helpers():
    for fn in (S2I.check_source, S2I.load_detector, S2I._venv_common, S2I.cmd_run, S2I.install_shim,
               S2I.shim_check, S2I.load_checkpoint):
        src = inspect.getsource(fn)
        assert "from tools" not in src and "import tools" not in src, fn.__name__
    top = [n for n in ast.parse(inspect.getsource(S2I)).body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert {n.module for n in top if isinstance(n, ast.ImportFrom)} <= {"__future__", "pathlib", "tools.p8_c1reach_s2"}
    assert len(S2I.WEIGHTS_SHA) == 64 and S2I.WEIGHTS_SIZE == 153959023   # 14.9
    assert S2I.SAFE_GLOBALS == ["collections.OrderedDict", "torch.FloatStorage", "torch._utils._rebuild_tensor_v2"]


def test_writes_and_names():
    src = inspect.getsource(S2I)
    tree = ast.parse(src)
    w = [ast.unparse(n.args[0]) for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "write_atomic"]
    a = [ast.unparse(n.args[0]) for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "atomic_write"]
    assert w == ["record_path", "home / 'smoke.json'", "out_d / ('iterdetr_probe.json' if probe else 'iterdetr.json')"]
    assert a == ["REPO / 'reports' / 'research' / name"] * 2
    assert "gsw_sac" not in src and "hou_cle" not in src


def test_probe_report_computes_no_c1_reach():
    src = inspect.getsource(S2I.cmd_report)
    assert 'x = {**x, "c1": [], "r23_low": []}' in src and "controls(frames, True)" in src


def test_parser_numpy_and_free_names():
    ok = ("def get_args_parser():\n    parser = argparse.ArgumentParser('x', add_help=False)\n"
          "    parser.add_argument('--position_embedding_scale', default=2 * np.pi, type=float)\n    return parser\n")
    assert abs(S2I.parser_from_source(ok).parse_args([]).position_embedding_scale - 2 * np.pi) < 1e-12
    bad = ok.replace("2 * np.pi", "config.x")
    with pytest.raises(SystemExit):
        S2I.parser_from_source(bad)
    fn = ast.parse(ok).body[0]
    assert S2I.parser_free_names(fn) == {"argparse", "np"}


def test_placeholders_raise_on_use(monkeypatch):
    import importlib.util
    import types
    if importlib.util.find_spec("torchvision") is None:              # fake torchvision.ops.misc on the system python
        for n in ("torchvision", "torchvision.ops", "torchvision.ops.misc"):
            monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
        monkeypatch.setattr(sys.modules["torchvision"], "ops", sys.modules["torchvision.ops"], raising=False)
        monkeypatch.setattr(sys.modules["torchvision.ops"], "misc", sys.modules["torchvision.ops.misc"], raising=False)
    import torchvision.ops.misc as tom
    if hasattr(tom, "_NewEmptyTensorOp"):
        monkeypatch.delattr(tom, "_NewEmptyTensorOp")
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "timm" or k.startswith("timm.")}
    try:
        rec = S2I.install_placeholders()
        assert set(rec) == {"torchvision.ops.misc._NewEmptyTensorOp", "timm.models.layers"}
        with pytest.raises(RuntimeError):
            tom._NewEmptyTensorOp.apply()
        from timm.models.layers import DropPath, to_2tuple, trunc_normal_
        for f in (DropPath, to_2tuple, trunc_normal_):
            with pytest.raises(RuntimeError):
                f(1)
    finally:
        for k in [k for k in sys.modules if k == "timm" or k.startswith("timm.")]:
            sys.modules.pop(k)
        sys.modules.update(saved)
        if hasattr(tom, "_NewEmptyTensorOp"):
            monkeypatch.delattr(tom, "_NewEmptyTensorOp", raising=False)


def test_naive_sampler_matches_grid_sample_and_pads_per_corner():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(3)
    N, M, D, Lq, P = 1, 2, 3, 4, 2
    shapes = [(4, 5), (2, 3)]
    S, L = sum(h * w for h, w in shapes), len(shapes)
    value = torch.rand(N, S, M, D, generator=g, dtype=torch.float64)
    loc = torch.rand(N, Lq, M, L, P, 2, generator=g, dtype=torch.float64) * 1.4 - 0.2
    w = torch.rand(N, Lq, M, L, P, generator=g, dtype=torch.float64)
    ref = torch.zeros(N, Lq, M, D, dtype=torch.float64)                  # torch's own grid_sample, per level
    start = 0
    for lv, (H, W) in enumerate(shapes):
        v = value[:, start:start + H * W].reshape(N, H, W, M, D).permute(0, 3, 4, 1, 2).reshape(N * M, D, H, W)
        grid = (2 * loc[:, :, :, lv] - 1).permute(0, 2, 1, 3, 4).reshape(N * M, Lq, P, 2)
        smp = F.grid_sample(v, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        smp = smp.reshape(N, M, D, Lq, P).permute(0, 3, 1, 4, 2)          # N, Lq, M, P, D
        ref += (smp * w[:, :, :, lv, :, None]).sum(3)
        start += H * W
    got = S2I.naive_ms_deform_attn(value.numpy(), np.array(shapes), loc.numpy(), w.numpy())
    assert np.abs(got - ref.reshape(N, Lq, M * D).numpy()).max() < 1e-12
    one = np.ones((1, 4, 1, 1))                                          # a 2 x 2 map of ones
    corner = S2I.naive_ms_deform_attn(one, np.array([[2, 2]]), np.zeros((1, 1, 1, 1, 1, 2)), np.ones((1, 1, 1, 1, 1)))
    assert abs(float(corner[0, 0, 0]) - 0.25) < 1e-12                    # only one of four corners is inside


def test_scan_globals_reads_without_executing(tmp_path):
    torch = pytest.importorskip("torch")
    ck = {"model": {"a": torch.ones(2)}, "args": argparse.Namespace(q=1), "epoch": 49}
    for legacy in (False, True):
        p = tmp_path / f"ck{int(legacy)}.pth"
        torch.save(ck, p, _use_new_zipfile_serialization=not legacy)
        g = S2I.scan_globals(p)
        assert "argparse.Namespace" in g and any("_rebuild_tensor" in x for x in g), (legacy, g)
        assert g == sorted(set(g))


def test_nms_and_foot_check_and_final_action():
    b = [[0, 0, 10, 10, 0.9, "p"], [0, 0, 10, 9, 0.8, "p"], [20, 0, 30, 10, 0.7, "p"], [0, 0, 10, 10, 0.4, "p"]]
    assert S2I.nms_boxes(b, 0.5) == [b[0], b[2]]
    ok = S2I.foot_check([(1.0, 1.0)] * 20)
    assert ok["flag"] is False
    assert S2I.foot_check([(1.0, 1.0)] * 18 + [(3.0, 1.0)] * 2)["flag"] is True       # share 0.90 vs 1.00
    assert S2I.foot_check([(1.4, 1.0)] * 20)["flag"] is True                          # median 0.4 ft larger
    kill = {"action": "kill: the CrowdHuman-detector line is closed for these sources"}
    short = {"action": "short of the bar: no arm; the detector line stays paused"}
    pas = {"action": "a training-arm design is justified (a union label set; E1b 2b's full bound first)"}
    assert S2I.final_action(kill, kill, {"flag": True})["action"] == S2I.PAUSED_FOOT
    assert S2I.final_action(short, short, {"flag": True})["action"] == S2I.PAUSED_FOOT
    assert S2I.final_action(kill, kill, {"flag": False})["action"] == kill["action"]
    assert S2I.final_action(pas, short, {"flag": False})["action"] == S2I.NOT_ROBUST_DUP
    assert S2I.final_action(pas, pas, {"flag": True})["action"] == pas["action"]       # the foot flag never makes a pass
    assert S2I.final_action(short, pas, {"flag": False})["action"] == short["action"]


def test_dup_increments_counts_overlapping_s2i_boxes():
    sv = [[10.0, 10.0], [11.0, 10.0]] + [[60.0 + 3 * k, 45.0] for k in range(8)]
    fr = {"sv": sv, "Ht": np.eye(3).tolist(), "inside": [True] * 10, "r23_post": [], "r23_low": [],
          "c1": [{"player": 0, "pid": 1, "unit": "D-i", "subclass": "C1a_other"}]}
    s_boxes = [[9.4, 4.0, 11.4, 10.0, 0.9, "p"], [10.0, 4.0, 12.0, 10.0, 0.9, "p"]]   # IoU 0.54, two players
    assert S2I.dup_increments(fr, [], s_boxes, 0.5) == (1, 1)
    assert S2I.dup_increments(fr, [], s_boxes[:1], 0.5) == (1, 0)


def test_probe_runs_once_and_detect_needs_a_passed_probe(tmp_path, monkeypatch):
    (tmp_path / "c1reach").mkdir()
    monkeypatch.setenv("V3_P8_ROOT", str(tmp_path))
    (tmp_path / "c1reach" / "iterdetr_probe.json").write_text("{}")
    with pytest.raises(SystemExit, match="runs once"):
        S2I.cmd_run(None, True)
    (tmp_path / "c1reach" / "iterdetr_probe.json").unlink()
    monkeypatch.setattr(S2I, "PROBE_REPORT", tmp_path / "repo" / "reports" / "research" / "p.json")
    monkeypatch.setattr(S2I, "_git", lambda repo, *a: "abc123\n")     # the report seen in git history
    with pytest.raises(SystemExit, match="git history"):
        S2I.cmd_run(None, True)
    monkeypatch.setattr(S2I, "_git", lambda repo, *a: "")
    S2I.PROBE_REPORT.parent.mkdir(parents=True)
    S2I.PROBE_REPORT.write_text("{}")
    with pytest.raises(SystemExit, match="report file"):
        S2I.cmd_run(None, True)
    monkeypatch.undo()
    monkeypatch.setenv("V3_P8_ROOT", str(tmp_path))
    boxes = {"w/1": [[0, 0, 1, 1, 0.9, "person"]]}
    rec = {"boxes": boxes, "boxes_sha256": S2I.boxes_digest(boxes)}
    (tmp_path / "c1reach" / "iterdetr_probe.json").write_text(json.dumps(rec))
    rp = tmp_path / "probe_report.json"
    monkeypatch.setattr(S2I, "PROBE_REPORT", rp)
    with pytest.raises(SystemExit, match="no probe report"):
        S2I.gate_probe_passed(tmp_path / "c1reach")
    rp.write_text(json.dumps({"passes": False, "boxes_sha256": rec["boxes_sha256"]}))
    with pytest.raises(SystemExit, match="does not pass"):
        S2I.gate_probe_passed(tmp_path / "c1reach")
    rp.write_text(json.dumps({"passes": True, "boxes_sha256": "0" * 64, "checks": {"timing": {"go_eligible": True}}}))
    with pytest.raises(SystemExit, match="does not match"):
        S2I.gate_probe_passed(tmp_path / "c1reach")
    rp.write_text(json.dumps({"passes": True, "boxes_sha256": rec["boxes_sha256"],
                              "checks": {"timing": {"go_eligible": False}}}))
    with pytest.raises(SystemExit, match="fix B"):
        S2I.gate_probe_passed(tmp_path / "c1reach")
    rp.write_text(json.dumps({"passes": True, "boxes_sha256": rec["boxes_sha256"],
                              "checks": {"timing": {"go_eligible": True}}}))
    assert S2I.gate_probe_passed(tmp_path / "c1reach")["boxes"] == boxes
    src = inspect.getsource(S2I.cmd_run)
    assert src.index("gate_probe_passed") < src.index("load_detector")          # fix B: before any load


def _zip_pickle(path, payload: bytes):
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", payload)


def test_scan_globals_protocol_4_memo_and_inst(tmp_path):
    import collections
    import pickle
    import pickletools
    obj = {"x": "a string memoized first", "lst": [1, 2, {"k": "v"}], "od": collections.OrderedDict(a=1),
           "args": argparse.Namespace(q=1), "again": argparse.Namespace(r=2), "tail": collections.Counter("ab")}
    for proto in (2, 3, 4, 5):
        raw = pickle.dumps(obj, protocol=proto)
        ops = {op.name for op, a, p in pickletools.genops(raw)}
        p = tmp_path / f"p{proto}.pth"
        _zip_pickle(p, raw)
        g = S2I.scan_globals(p)
        assert {"argparse.Namespace", "collections.OrderedDict", "collections.Counter"} <= set(g), (proto, g)
        if proto >= 4:
            assert "STACK_GLOBAL" in ops and "MEMOIZE" in ops                 # the case fix A is about
    q = tmp_path / "inst.pth"
    _zip_pickle(q, b"(iargparse\nNamespace\n.")                              # INST, protocol 0
    assert S2I.scan_globals(q) == ["argparse.Namespace"]
    r = tmp_path / "odd.pth"
    _zip_pickle(r, b"\x80\x04K\x01K\x02\x93.")                                # STACK_GLOBAL on two ints: refused
    with pytest.raises(SystemExit):
        S2I.scan_globals(r)


def test_scan_globals_torch_protocol_4(tmp_path):
    torch = pytest.importorskip("torch")
    p = tmp_path / "ck4.pth"
    torch.save({"model": {"a": torch.ones(2), "b": torch.zeros(3)}, "args": argparse.Namespace(q=1), "epoch": 49},
               p, pickle_protocol=4)
    g = S2I.scan_globals(p)
    assert "argparse.Namespace" in g and any("_rebuild_tensor" in x for x in g), g


def test_head5_drop_is_exact_and_recorded(tmp_path):
    torch = pytest.importorskip("torch")

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(2, 2)
    assert len(S2I.HEAD5_KEYS) == 12 and len(set(S2I.HEAD5_KEYS)) == 12
    six = {f"bbox_embed.5.layers.{i}.{w}" for i in range(3) for w in ("weight", "bias")}
    assert set(S2I.HEAD5_KEYS) == six | {"transformer.decoder." + k for k in six}
    m = M()
    base = dict(m.state_dict())
    extra = {k: torch.zeros(1) for k in S2I.HEAD5_KEYS}
    rec = tmp_path / "load.json"
    plan = S2I.strict_load(m, {**base, **extra}, rec)                  # exactly the 12: dropped, loaded strictly
    assert plan["ok"] and plan["dropped"] == sorted(S2I.HEAD5_KEYS) and plan["missing"] == []
    assert json.loads(rec.read_text())["dropped"] == sorted(S2I.HEAD5_KEYS)
    plan = S2I.strict_load(m, base, rec)                                # nothing extra: fine, nothing dropped
    assert plan["ok"] and plan["dropped"] == []
    with pytest.raises(SystemExit):                                     # a 13th unexpected key stops
        S2I.strict_load(m, {**base, **extra, "bbox_embed.6.layers.0.bias": torch.zeros(1)}, rec)
    r = json.loads(rec.read_text())
    assert not r["ok"] and len(r["unexpected"]) == 13 and r["dropped"] == []
    with pytest.raises(SystemExit):                                     # a missing key stops, recorded first
        S2I.strict_load(m, {**{k: v for k, v in base.items() if k != "a.bias"}, **extra}, rec)
    r = json.loads(rec.read_text())
    assert r["missing"] == ["a.bias"] and not r["ok"]
    with pytest.raises(SystemExit):                                     # only part of the 12 is not the exception
        S2I.strict_load(m, {**base, **{k: torch.zeros(1) for k in S2I.HEAD5_KEYS[:6]}}, rec)
