"""Check imports, supplied observers and a short paired simulation."""
import importlib.util
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("six", ROOT / "grokking_six" / "run.py")
six = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = six
spec.loader.exec_module(six)
import torch

torch.set_num_threads(1)
r = six.r
cfg = replace(r.ep.p.linear.Config(), horizon=40, change_tick=20)
r.ev.CausalSensor = r.od.AdaptiveSensor
for seed in six.SEEDS:
    observer = r.base(seed)
    tape = r.od.make_tape(cfg, "joint_qr_jump", 2, 918273)
    with torch.inference_mode():
        _, trace = r.ev.feedback_batch(cfg, [tape], observer, return_traces=True)
    assert trace["truth"].shape == (1, cfg.horizon, 2)
    net = six.build_net(12, "gated_adaptive")
    assert net(torch.zeros(2, 12)).shape == (2, 2)
print("Observer checkpoints, simulation and gated network: OK")
