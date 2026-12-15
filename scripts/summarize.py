"""Print paired development metrics from a completed run."""
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
run = Path(os.environ.get("GROKKING_RUN_DIR", root / "runs" / "six"))
result = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
print("Domain | Delay (ms) | Arm | Tracking RMSE change | Control difference")
for cell in result["cells"]:
    print(f'{cell["domain"]} | {cell["delay_ms"]} | {cell["arm"]} | '
          f'{100 * cell["tracking_rmse"]["relative_change"]:+.3f}% | '
          f'{cell["control_integral"]["difference"]:+.5g}')
