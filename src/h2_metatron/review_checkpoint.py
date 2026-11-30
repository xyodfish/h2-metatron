"""Generate a three-policy video and paired metrics from one fixed evaluation."""
import argparse
import json
from pathlib import Path

from .evaluate import evaluate


def compare(baseline, current):
    before = {(r["case"], r["actor"]): r for r in baseline["cases"]}
    paired = []
    for r in current["cases"]:
        old = before[r["case"], r["actor"]]
        if (r["clip"], r["horizon"]) != (old["clip"], old["horizon"]):
            raise ValueError("fixed case changed between checkpoints")
        paired.append(dict(case=r["case"], actor=r["actor"],
                           completed=[old["completed"],r["completed"]],
                           steps=[old["steps"],r["steps"]],
                           mean_cm_over_surviving_frames=[old["error_cm"],r["error_cm"]]))
    return dict(iterations=[baseline["iteration"],current["iteration"]],
                completion_before=baseline["completion_rate"],
                completion_after=current["completion_rate"], paired=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("directory",type=Path)
    parser.add_argument("baseline",type=Path)
    args = parser.parse_args()
    result = evaluate(args.checkpoint,trace_dir=args.directory)
    (args.directory/"eval.json").write_text(json.dumps(result,indent=2))
    paired = compare(json.loads(args.baseline.read_text()),result)
    (args.directory/"comparison.json").write_text(json.dumps(paired,indent=2))
    from .render_review import render
    render(args.directory)
