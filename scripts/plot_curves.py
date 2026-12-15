"""Plot training, validation and development learning curves."""
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
run = Path(os.environ.get("GROKKING_RUN_DIR", root / "runs" / "six"))
files = sorted(run.glob("curve_*.json"))
if not files:
    raise SystemExit("Run strategy training to generate curve files.")
fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
for file in files:
    rows = json.loads(file.read_text(encoding="utf-8"))
    label = file.stem.removeprefix("curve_")
    for ax, metric in zip(axes, ("train_nmse", "validation_nmse", "ood_80ms_nmse")):
        ax.plot([r["step"] for r in rows], [r[metric] for r in rows], label=label)
        ax.set_title(metric.replace("_", " "))
        ax.set_xlabel("Training step")
        ax.set_ylabel("Normalized MSE")
axes[-1].legend(fontsize=6, ncol=2)
out = run / "learning_curves.png"
fig.savefig(out, dpi=180)
plt.close(fig)
print(out)
