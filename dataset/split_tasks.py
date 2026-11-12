import json
import random
from pathlib import Path

verified_path = Path("data/verified_tasks.json")
tasks_path = Path("data/tasks_candidates.json")

verified = {r["pr"]: r for r in json.loads(verified_path.read_text(encoding="utf-8"))}
tasks = json.loads(tasks_path.read_text(encoding="utf-8"))

final = [
    {
        **t,
        "fail_to_pass": verified[t["pr"]]["fail_to_pass"],
        "groups": verified[t["pr"]].get("groups", ["test"]),
        "verdict": verified[t["pr"]]["verdict"],
    }
    for t in tasks
    if t["pr"] in verified and verified[t["pr"]]["verdict"] in ("ok", "partial")
]

random.Random(0).shuffle(final)  # fixed seed: same split every time
n_dev = round(0.3 * len(final))
dev, test = final[:n_dev], final[n_dev:]

Path("tasks").mkdir(exist_ok=True)
Path("tasks/dev.json").write_text(json.dumps(dev, indent=1), encoding="utf-8")
Path("tasks/test.json").write_text(json.dumps(test, indent=1), encoding="utf-8")
print("dev:", len(dev), "test:", len(test))
