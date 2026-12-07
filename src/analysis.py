"""Compute the pilot split-half diagnostic after recording the context-distance decision."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import statistics

import yaml


def fork_influence(a, b):
    """Unbiased cross-branch disagreement minus mean within-branch disagreement."""
    if min(len(a), len(b)) < 2:
        raise ValueError("Each branch needs at least two valid answers")
    ca, cb = Counter(a), Counter(b)
    cross_match = sum(n * cb[k] for k, n in ca.items()) / (len(a) * len(b))
    within_a = sum(n * (n - 1) for n in ca.values()) / (len(a) * (len(a) - 1))
    within_b = sum(n * (n - 1) for n in cb.values()) / (len(b) * (len(b) - 1))
    return (within_a + within_b) / 2 - cross_match


def split_half(rows):
    groups = defaultdict(dict)
    for row in rows:
        values = groups[(row["split"], row["row_index"], row["position"])]
        key = (row["candidate"], row["repeat"])
        if key in values:
            raise ValueError(f"Duplicate pilot rollout: {key}")
        values[key] = row["answer"] if row["valid"] else None
    expected = {(branch, i) for branch in "AB" for i in range(1, 9)}
    first, second = [], []
    for values in groups.values():
        if values.keys() != expected:
            raise ValueError("Expected A and B with repeat IDs 1 through 8 at every pilot site")
        pair = []
        for start in (1, 5):
            samples = [[values[branch, i] for i in range(start, start + 4)
                        if values[branch, i] is not None] for branch in "AB"]
            if min(map(len, samples)) >= 2:
                pair.append(fork_influence(*samples))
        if len(pair) == 2:
            first.append(pair[0])
            second.append(pair[1])
    correlation = None
    if len(set(first)) > 1 and len(set(second)) > 1:
        correlation = statistics.correlation(first, second)
    return {"sampled_sites": len(groups), "paired_usable_sites": len(first),
            "first_half_I_range": [min(first), max(first)] if first else None,
            "second_half_I_range": [min(second), max(second)] if second else None,
            "pearson_across_sites": correlation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--use-d-ctx", choices=["yes", "no"], help="Must agree with the recorded study decision")
    args = parser.parse_args()
    directory = args.pilot_dir
    # pilot_summary is published only after all raw output files are committed.
    summary = json.loads((directory / "pilot_summary.json").read_text())
    probe = json.loads((directory / "context_benchmark.json").read_text())
    configured = yaml.safe_load(Path("study.yaml").read_text()).get("use_d_ctx")
    if args.use_d_ctx is None and configured is None:
        parser.error("Record the use_d_ctx decision before running the split-half diagnostic")
    enabled = configured if args.use_d_ctx is None else args.use_d_ctx == "yes"
    if configured is not None and enabled != configured:
        parser.error("The requested use_d_ctx setting differs from the recorded study decision")
    if enabled and not probe["verified"]:
        parser.error("Layer 14 was not verified in this pilot")
    decision_path = directory / "context_decision.json"
    with (directory / ".pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if decision_path.exists():
            if json.loads(decision_path.read_text())["use_d_ctx"] != enabled:
                parser.error("The previously recorded use_d_ctx decision differs")
        else:
            decision = {"use_d_ctx": enabled, "recorded_at": datetime.now(timezone.utc).isoformat()}
            tmp = decision_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(decision) + "\n")
            tmp.replace(decision_path)
        with (directory / "rollouts.jsonl").open() as stream:
            result = split_half(json.loads(line) for line in stream)
        if result["sampled_sites"] != summary["selected_sites"]:
            raise ValueError("Rollout site count differs from pilot summary")
        output = directory / "split_half.json"
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
