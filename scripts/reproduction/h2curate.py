import json, os
import numpy as np
from pathlib import Path

data = json.loads(
    Path(
        os.environ.get(
            "H2_SHOWCASE_CANDIDATES", "runs/reproduction/h2_final_candidates.json"
        )
    ).read_text()
)
for r in data:
    f = r["frames"]
    a = np.array([v["actual_xyz"] for v in f])
    b = np.array([v["reference_xyz"] for v in f])
    r["mean"] = float(np.linalg.norm(a - b, axis=-1).mean() * 100)
    r["motion"] = float(np.linalg.norm(np.diff(b, axis=0), axis=-1).sum(0).mean())
    r["time"] = len(f) / 50
if __name__ == "__main__":
    for n in dict.fromkeys(x["title"] for x in data):
        print(
            n,
            [
                (
                    r["start"],
                    r["time"],
                    round(r["mean"], 1),
                    round(r["motion"], 2),
                    r["end"],
                )
                for r in data
                if r["title"] == n
            ],
        )
