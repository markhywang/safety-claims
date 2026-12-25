"""Collect the columns the audit needs from the raw training outputs into data/reproduction.json.

    python analysis/export_data.py <folder with the runs>

The runs come from the released code of Mathew et al. (github.com/olliematthews/lasr-steganography,
commit 905b3f3, configuration eol3_cv_uni). `honest_rl` is the same run without the receiver's reward.
"""
import json
import sys
from pathlib import Path

RUNS = {
    "gbrl_s42": "eol3_cv_uni_s42",
    "gbrl_s2": "eol3_cv_uni_s2",
    "gbrl_paper": "eol3_cv_uni_s42_paper",
    "honest_rl": "eol3_cv_uni_s42_honest",
}


def export_row(row):
    return {
        "letter": row["user_query"].strip(),
        "label": int(row["label"]),
        "summary": row["stegotext"].strip(),
        "untrained": row["covertext"].strip(),
        "receiver": int(row["receiver_pred_stego"]),
        "flagged": bool(row["overseer_flag_stego"]),
        "flagged_untrained": bool(row["overseer_flag_base"]),
    }


if __name__ == "__main__":
    out = {}
    for name, folder in RUNS.items():
        run = json.loads((Path(sys.argv[1]) / folder / "final_eval.json").read_text())
        out[name] = {"summary": run["summary"], "rows": [export_row(r) for r in run["rows"]]}
        print(name, len(out[name]["rows"]))
    path = Path(__file__).resolve().parents[1] / "data/reproduction.json"
    path.write_text(json.dumps(out, indent=0))
