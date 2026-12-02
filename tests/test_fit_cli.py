"""End to end: tiny training runs (incl. a branch) -> fit.py fit -> analysis files."""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import tiny_cfg  # noqa: E402
from train import run  # noqa: E402
import fit  # noqa: E402


def test_fit_end_to_end(tmp_path, tiny_data):
    kw = dict(steps=60, eval_interval=5)
    _, trunk = run(tiny_cfg(tmp_path, tiny_data, schedule="constant", steps=120, save_at="45",
                            eval_interval=5), verbose=False)
    run(tiny_cfg(tmp_path, tiny_data, schedule="cosine", **kw), verbose=False)
    run(tiny_cfg(tmp_path, tiny_data, schedule="wsd", cooldown_frac=0.25, trunk=trunk["name"], **kw),
        verbose=False)
    conf = tmp_path / "fit.yaml"
    conf.write_text("min_step: 10\nlaws:\n  noanneal: {}\n  tissue: {}\n  mpl: {max_starts: 2}\n"
                    "fit_sets:\n  F2: ['constant@120:60', 'cosine@60']\n")
    out = tmp_path / "analysis"
    fit.main(["fit", "--config", str(conf), "--results", str(tmp_path / "results"), "--out", str(out)])
    fits = json.loads((out / "fits.json").read_text())
    assert {f["law"] for f in fits} == {"noanneal", "tissue", "mpl"}
    with open(out / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    roles = {(r["law"], r["role"], r["scope"]) for r in rows}
    assert ("tissue", "wsd_sqrt0.25@60", "unseen") in roles          # branch run, stitched to trunk
    assert ("tissue", "constant@120", "extrapolate") in roles        # steps 65..120 past the cap
    assert ("tissue", "cosine@60", "unseen") not in roles            # in the fit set
    # the stitched branch curve starts at the trunk's early steps
    runs = fit.load_runs(str(tmp_path / "results"))
    br = [r["curve"] for r in runs.values() if r["curve"].meta["role"] == "wsd_sqrt0.25@60"][0]
    assert br.steps[0] == 0 and br.steps[-1] == 60
