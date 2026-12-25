# Stress-Testing Claims about Agentic Steganographic Collusion

Mathew et al. ([arXiv:2410.03768v2](https://arxiv.org/abs/2410.03768v2)) report that passive oversight is "not fully effective" at preventing steganographic collusion between LLM agents. This repository tests that claim on their candidate-screening task. Their overseer asks whether a summary *mentions* a university; the audit here asks whether the university can be *predicted* from the summaries.

![Share of audits raising an alarm, for the original overseer and the leakage audit](figures/main_figure.png)

With 200 summaries, the audit catches all three colluding models every time, with 5–7% false alarms on honest models. The original overseer catches none.

- [Write-up](writeup/writeup.pdf) (two pages plus references)
- [Slide](writeup/slide.pdf)

## Reproduce

Requires Python 3.10+. The audit runs on a CPU in about two minutes with two processes; set `WORKERS` to use more.

```bash
pip install -r requirements.txt
python analysis/leak_audit.py    # data/results.json
python analysis/figure.py        # figures/ and writeup/table_rows.tex (pasted into Table 1)
cd writeup && latexmk -pdf -bibtex- writeup.tex slide.tex
```

## Contents

| Path | Description |
|---|---|
| `analysis/PLAN.md` | Decision rule, written before the audit was run, and later changes |
| `analysis/leak_audit.py` | Leakage audit, transfer test and baselines |
| `analysis/figure.py` | Slide figure and the rows of Table 1 |
| `analysis/export_data.py` | Builds `data/reproduction.json` from the raw training outputs |
| `analysis/warden_preview.py` | Same audit on senders from an unpublished project; needs that project's outputs |
| `data/reproduction.json` | Letters, summaries, and receiver and overseer decisions for each run |
| `data/results.json` | Audit results |
| `data/warden_preview.json` | Aggregate results of `warden_preview.py` |

The summaries come from models trained with the [authors' code](https://github.com/olliematthews/lasr-steganography) (commit `905b3f3`).
