"""Run the training pilot and summarize sampling quality before inspecting fork effects."""

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import yaml

from src.traces import TraceGenerator


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def checkpoint(path, build):
    """The enclosing pilot holds the run lock. Only a renamed batch is complete."""
    if path.exists():
        return json.loads(path.read_text())
    data = build()
    save_json(path, data)
    return data


@torch.inference_mode()
def benchmark_context(model, site):
    block = 14
    layers = model.model.layers
    result = {"layer_one_based": block, "block_index": block - 1,
              "hidden_states_index": block, "prefix_tokens": len(site["prefix_ids"])}
    if len(layers) <= block:
        return dict(result, verified=False, reason="Layer 14 could not be checked as an intermediate layer")
    pair = torch.tensor(
        [site["prefix_ids"] + [c["id"]] for c in site["candidates"][:2]], device=model.device
    )
    captured = []

    def observe(module, inputs, output):
        tensor = output[0] if isinstance(output, tuple) else output
        captured.append(tensor[:, -1, :].clone())

    def extract():
        state = model.model(pair, use_cache=False, output_hidden_states=True).hidden_states[block]
        return state[:, -1, :]

    hook = layers[block - 1].register_forward_hook(observe)
    try:
        states = extract()
    finally:
        hook.remove()
    if len(captured) != 1 or not torch.equal(captured[0], states) or not torch.isfinite(states).all():
        return dict(result, verified=False, reason="Returned states failed the layer-14 forward-hook check")

    # Measure the entire additional A/B forward and distance, including GPU completion.
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = perf_counter()
        a, b = extract().float().unbind()
        distance = (1 - F.cosine_similarity(a, b, dim=0)).item()
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    return dict(result, verified=True, probe_distance=distance, seconds=times,
                median_seconds=median(times))


def timed_rollouts(generator, trace, site):
    torch.cuda.synchronize()
    start = perf_counter()
    rows = generator.rollouts(trace, site)
    torch.cuda.synchronize()
    return {"seconds": perf_counter() - start, "rows": rows}


def probe_site(model, site, index):
    try:
        result = benchmark_context(model, site)
    except (RuntimeError, IndexError, AttributeError) as error:
        result = {"verified": False, "reason": str(error)}
    return dict(result, row_index=index, position=site["position"])


def fraction(count, total):
    return count / total if total else None


def quality_summary(traces, batches):
    sites = [site for trace in traces for site in trace["sites"]]
    rows = [row for batch in batches for row in batch["rows"]]
    seconds = sum(batch["seconds"] for batch in batches)
    lengths = [row["effective_length"] for row in rows]
    n_selected = sum(bool(t["sites"]) for t in traces)
    c_questions = sum(any(s["c_eligible"] for s in t["sites"]) for t in traces)
    c_sites = sum(s["c_eligible"] for s in sites)
    valid = sum(row["valid"] for row in rows)
    parsed = sum(row["answer"] is not None for row in rows)
    truncated = sum(row["stop_reason"] == "length" for row in rows)
    mass = [site["probability_mass"] for site in sites]
    rows_by_question = defaultdict(list)
    for row in rows:
        rows_by_question[row["row_index"]].append(row)
    by_question = []
    for trace in traces:
        index = trace["pilot_question"]["row_index"]
        group = rows_by_question[index]
        by_question.append({
            "row_index": index, "sites": len(trace["sites"]), "rollouts": len(group),
            "parsed": sum(r["answer"] is not None for r in group),
            "valid_eos_numeric": sum(r["valid"] for r in group),
            "truncated": sum(r["stop_reason"] == "length" for r in group),
        })
    return {
        "questions": len(traces), "questions_with_sites": n_selected, "selected_sites": len(sites),
        "question_status": dict(Counter(t["status"] for t in traces)),
        "c_eligible_questions": c_questions, "c_eligible_sites": c_sites,
        "c_rate_among_selected_questions": fraction(c_questions, n_selected),
        "c_rate_among_selected_sites": fraction(c_sites, len(sites)),
        "mean_selected_top2_mass": mean(mass) if mass else None,
        "median_selected_top2_mass": median(mass) if mass else None,
        "reference_stop_reasons": dict(Counter(t["reference"]["stop_reason"] for t in traces)),
        "reference_answer_sources": dict(Counter(t["reference"]["source"] or "missing" for t in traces)),
        "rollouts": len(rows), "parsed": parsed, "parse_rate": fraction(parsed, len(rows)),
        "valid_eos_numeric": valid, "valid_rate": fraction(valid, len(rows)),
        "truncated": truncated, "truncation_rate": fraction(truncated, len(rows)),
        "answer_sources": dict(Counter(row["source"] or "missing" for row in rows)),
        "valid_by_branch": {
            name: {"valid": sum(r["valid"] for r in rows if r["candidate"] == name),
                   "total": sum(r["candidate"] == name for r in rows)}
            for name in ("A", "B")
        },
        "argmax_mismatches": sum(len(t["reference"]["argmax_mismatches"]) for t in traces),
        "replay_mismatches": sum(s["replay_argmax"] != s["candidates"][0]["id"] for s in sites),
        "mean_new_tokens": mean(lengths) if lengths else None,
        "median_new_tokens": median(lengths) if lengths else None,
        "total_new_tokens": sum(lengths), "rollout_batch_seconds": seconds,
        "rollout_tokens_per_second": fraction(sum(lengths), seconds),
        "by_question": by_question,
    }


def write_jsonl(path, records):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    temporary.replace(path)


def run_pilot(config, prepared, directory):
    generator = TraceGenerator(config, prepared)
    pilot = generator.manifest["pilot"]
    if len(pilot) != config["sampling"]["pilot_questions"]:
        raise ValueError("The pilot size in the configuration and saved split disagree")
    protocol = {
        "config": config, "splits_sha256": generator.sha, "gpu": torch.cuda.get_device_name(),
        "dtype": str(generator.model.dtype),
        "generation": {"reference": generator.greedy.to_dict(), "rollout": generator.sampling.to_dict()},
        "packages": {p: version(p) for p in ("torch", "transformers", "datasets", "pyarrow")},
        "code_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("answers.py", "traces.py", "rollouts.py", "pilot.py")
        },
    }
    saved = checkpoint(directory / "pilot_protocol.json", lambda: protocol)
    if saved != json.loads(json.dumps(protocol)):
        raise ValueError("The saved pilot used a different protocol. Use a new output directory.")
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    traces, batches = [], []
    probe = None
    limit = config["sampling"]["pilot_sites_per_question"]
    repeats = config["sampling"]["pilot_rollouts_per_branch"]
    for row in pilot:
        order, index = row["order"], row["row_index"]
        trace = checkpoint(
            checkpoints / f"train-{index}.json",
            lambda: generator.trace_question(order, stage="pilot", limit=limit),
        )
        traces.append(trace)
        for site in trace["sites"]:
            if probe is None:
                probe = checkpoint(directory / "context_benchmark.json",
                                   lambda: probe_site(generator.model, site, index))
            batch = checkpoint(
                checkpoints / f"train-{index}-pos-{site['position']}-AB.json",
                lambda: timed_rollouts(generator, trace, site),
            )
            keys = [(r["split"], r["row_index"], r["position"], r["candidate_id"], r["repeat"]) for r in batch["rows"]]
            expected = [("train", index, site["position"], c["id"], i)
                        for c in site["candidates"][:2] for i in range(1, repeats + 1)]
            if keys != expected:
                raise ValueError(f"Incomplete or misordered A/B batch at row {index}, position {site['position']}")
            batches.append(batch)
        print(f"Pilot {order}/{len(pilot)}: row {index}, {trace['status']}, {len(trace['sites'])} sites", flush=True)

    if probe is None:
        save_json(directory / "context_benchmark.json", {"verified": False, "reason": "No eligible site"})
    write_jsonl(directory / "traces.jsonl", (dict(t, sites=[s["position"] for s in t["sites"]]) for t in traces))
    write_jsonl(directory / "rollouts.jsonl", (r for b in batches for r in b["rows"]))
    site_rows = [
        dict(site, split="train", row_index=t["pilot_question"]["row_index"])
        for t in traces for site in t["sites"]
    ]
    site_table = pa.Table.from_pylist(site_rows) if site_rows else pa.table({
        "split": pa.array([], type=pa.string()), "row_index": pa.array([], type=pa.int64()),
        "position": pa.array([], type=pa.int64()),
    })
    tmp = directory / "sites.parquet.tmp"
    pq.write_table(site_table, tmp)
    tmp.replace(directory / "sites.parquet")
    summary = quality_summary(traces, batches)
    save_json(directory / "pilot_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_question"}, indent=2))
    if probe:
        print("Layer 14 benchmark:", json.dumps(probe))
    print(f"Summary and context benchmark saved to {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--resume-dir", type=Path, help="Reuse a previous pilot's completed batches")
    args = parser.parse_args()
    directory = args.resume_dir or Path(os.environ["RUN_DIR"])
    if args.resume_dir and not (directory / "pilot_protocol.json").is_file():
        parser.error("--resume-dir must point to an existing pilot run")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_pilot(yaml.safe_load(Path("study.yaml").read_text()), args.prepared, directory)


if __name__ == "__main__":
    main()
