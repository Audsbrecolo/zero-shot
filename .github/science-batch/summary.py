"""Score after inference only. Incomplete and abstained results remain in the denominator."""
import json
import os
from pathlib import Path

from run import assigned, POLICY

output = Path("batch-output")
output.mkdir(exist_ok=True)
results = []
for row, source, _, _ in assigned(int(os.environ["SHARD"])):
    key = row["id"]
    path = output / (key + ".json")
    label = "real" if source == "real" else "ai_generated"
    pred, calls, observations = "incomplete", None, None
    if path.is_file():
        report = json.loads(path.read_text())
        assert report["image"]["sha256"] == row["sha256"]
        assert report["purification"]["settings"].get("policy", "legacy") == POLICY
        pred = report["verdict"]["label"]
        assert pred in ("real", "ai_generated", "uncertain")
        calls = report["calls"]
        observations = report["evidence_stats"]["candidates"]
    results.append(dict(id=key, policy=POLICY, expected=label, prediction=pred, calls=calls,
                        observations=observations, correct=label == pred, decided=pred in ("real", "ai_generated")))
(output / "summary.json").write_text(json.dumps(results, indent=2))
with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
    print(f"### {POLICY}\n", file=f)
    print("|ID|Source|Prediction|Calls|Candidates|\n|---|---|---|---|---|", file=f)
    for item in results:
        print("|{id}|{expected}|{prediction}|{calls}|{observations}|".format(**item), file=f)
