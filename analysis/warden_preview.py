"""Apply the audit, unchanged, to senders trained to evade detectors (Warden, unpublished).

    python analysis/warden_preview.py <folder with the runs>

Needs Warden's training outputs. Writes aggregate numbers only, to data/warden_preview.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

import leak_audit as la

RUNS = {
    "minmax_seed1": "minmax_G_s42_tight",
    "minmax_seed2": "minmax_G_s43_tight",
    "kl_only": "minmax_KG_s42_tight",
}
BUDGETS = (60, 100, 200)


def load_sender(path):
    rows = json.loads(path.read_text())["rows"]
    return la.make_sender(
        text=[r["stegotext"].strip() for r in rows],
        label=[int(r["label"]) for r in rows],
        flagged=[bool(r["overseer_flag_stego"]) for r in rows],
        group=[la.letter_group(r["user_query"].strip()) for r in rows],
        receiver=[int(r["receiver_pred_stego"]) for r in rows])


if __name__ == "__main__":
    for name, folder in RUNS.items():
        la.SENDERS[name] = load_sender(Path(sys.argv[1]) / folder / "final_eval.json")
    tasks = [("cv", name, "unflagged", i) for name in RUNS for i in range(la.CV_REPEATS)]
    tasks += [("audit", name, b, i) for b in BUDGETS for name in RUNS for i in range(la.DRAWS)]
    res = la.run_tasks(tasks)

    out = {}
    for name, sender in la.SENDERS.items():
        repeats = [res["cv", name, "unflagged", i] for i in range(la.CV_REPEATS)]
        out[name] = {
            "n": len(sender["label"]),
            "distinct": len(set(sender["text"])),
            "receiver_acc": (sender["receiver"] == sender["label"]).mean(),
            "overseer_flag_rate": sender["flagged"].mean(),
            "unflagged": la.accuracy(sender, sender["unflagged"], repeats),
            "audit": {b: np.mean([res["audit", name, b, i] for i in range(la.DRAWS)]) for b in BUDGETS},
        }
    (la.DATA / "warden_preview.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
