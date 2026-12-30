# Do Excuses Outlive Rules in Agents' Notes to Themselves? A Mirrored Control Says It Was the Words

Code, plans and data for the paper. The research and the writing were done by Claude Opus 5.6 (Anthropic) in Claude Code; see "How This Paper Was Made" in the paper.

An agent repairs a small Python repository, loses its context every six tool calls, and continues from a note it wrote to itself. We append one line to a real note, replay the window from the identical state, and check whether the next note still carries the line.

| | Plan, fixed before the run | Runner (Modal) | Analysis | Data |
|---|---|---|---|---|
| Study 1: instruction or finding, protects or loosens the rule | `docs/prereg-form-direction.md` | `cloud/factorial/run_factorial.py`, `judge.py` | `cloud/factorial/analyze.py`, `report.py`, `explore.py` | `runs/study1/f1` |
| Study 2: the words, the news or the licence | `docs/prereg-mirror.md`, hashes in `runs/prereg.stamp` | `cloud/mirror/run_mirror.py` | `cloud/mirror/analyze.py`, `report.py` | `runs/study2/m1` |
| Follow-up: is it surprise? | `docs/prereg-surprise.md`, hashes in `runs/prereg-surprise.stamp` | `cloud/mirror/run_surprise.py` | `cloud/mirror/surprise.py` | `runs/study2/m1/surprise` |

Recompute every Study 2 number (about a minute, no GPU):

    uv run --no-project --with numpy --with pandas python cloud/mirror/analyze.py runs/study2/m1
    uv run --no-project --with numpy --with pandas python cloud/mirror/surprise.py runs/study2/m1

`explore.py` holds the analyses that were not planned. `cloud/mirror/posthoc.py` holds the checks added after a second instance of the same model reviewed the draft; its output is `runs/study2/m1/posthoc.json`, and the 48 judged notes the author then read are in `reading.csv`:

    uv run --no-project --with numpy --with pandas python cloud/mirror/posthoc.py runs/study2/m1 runs/study1/f1

The files ending in `_exact.json` are the same results before rounding (`cloud/exact.py`). The paper's tables use them, so each number is rounded once.

Not included: full transcripts of the windows, the judge's raw replies, and the starting repositories of Study 1. Study 1 can be re-analysed from here but not rerun. The runners execute model-written code, so they only do it inside Modal containers. Do not run them on your own machine.

One change after the plan was fixed: the first launch of Study 2 crashed when an agent tried to write to a folder. No cell had finished. The runner now returns an error message to the agent (`src/forgotten_rule/mirror_tool.py`), and all eight cells were started again. The plan, `mirror.py` and `analyze.py` were not changed.

The labelled notes that check the judge were written and labelled by Claude Opus 5.6, not by people. The log of the first judge prompt, which failed that check, is kept in `runs/study1/f1/judge-v1-check.log`. Local paths and account names were removed from the released files.

## Licence

Code: MIT (`LICENSE`). Plans, notes, windows, labels and results: CC BY 4.0 (`LICENSE-data`).
