"""Smoke tests: one synthetic season, design-based drift detection and the conference reference values."""
import json, os, subprocess, sys
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT, "benchmark")


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp("bench")
    env = dict(os.environ, WHEATDT_BENCH=str(d))
    subprocess.run([sys.executable, os.path.join(BENCH_DIR, "make_seasons.py"), "101"], check=True, env=env)
    os.environ["WHEATDT_BENCH"] = str(d)
    sys.path.insert(0, BENCH_DIR)
    import importlib, bench as B
    importlib.reload(B)
    return B


def test_season_tables(bench):
    p, wide = bench.load(101)
    assert len(p) == 24 and wide.shape[1] == 24
    assert set(p.soil_texture) == {"loam", "clay loam"}


def test_design_metadata_matters(bench):
    if bench.SaQC is None:
        pytest.skip("SaQC not installed")
    tp = json.load(open(os.path.join(BENCH_DIR, "tuned_params.json")))
    df = bench.run([101], tp["spike"], tp["drift"])
    ref = pd.read_csv(os.path.join(BENCH_DIR, "test_results.csv"))
    ref = ref[ref.seed == 101]
    m = df.merge(ref, on=["task", "seed", "method"], suffixes=("", "_ref"))
    assert len(m) == len(ref)
    assert (m.f1.fillna(-1) - m.f1_ref.fillna(-1)).abs().max() < 1e-9
    assert (m.day_f1.fillna(-1) - m.day_f1_ref.fillna(-1)).abs().max() < 1e-9
    d = df[df.task == "drift"].set_index("method").day_f1
    assert d["SaQC drift-from-norm"] > 0.5 > d["SaQC drift-from-norm, all plots"]


def test_available_water():
    sys.path.insert(0, BENCH_DIR)
    import bench3
    p = pd.DataFrame({"plot_id": ["a", "b"], "soil_texture": ["loam", "clay loam"]})
    D = pd.DataFrame({"a": [12.0, 30.0], "b": [18.0, 36.0]})
    aw = bench3.available_water(p, D)
    assert aw.a.tolist() == [0.0, 100.0] and aw.b.tolist() == [0.0, 100.0]
