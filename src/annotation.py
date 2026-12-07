"""Export the pilot semantic-label calibration sheet on a Rusty CPU node."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from transformers import AutoTokenizer


LABELS = {
    "同一步骤的不同措辞": "运算、对象、数量和条件相同，仅表达不同。",
    "改变数学步骤": "当前前缀足以判断运算、数量、对象或条件发生变化。",
    "信息不足": "子词、标点或语法选择需要更多下文才能判断。",
}


def calibration_items(traces, sites, tokenizer, seed):
    questions = {t["pilot_question"]["row_index"]: t for t in traces}
    by_question = defaultdict(dict)
    for site in sites:
        index, position = site["row_index"], site["position"]
        if site["split"] != "train" or position in by_question[index]:
            raise ValueError("Expected unique training sites for calibration")
        by_question[index][position] = site
    expected = {(i, p) for i, trace in questions.items() for p in trace["sites"]}
    if expected != {(i, p) for i, items in by_question.items() for p in items}:
        raise ValueError("The pilot trace and site files describe different positions")

    rng = random.Random(f"{seed}:pilot:annotation-calibration")
    sampled = rng.sample(sorted(by_question), min(8, len(by_question)))
    public, private = [], []
    for ordinal, index in enumerate(sampled, start=1):
        position = rng.choice(sorted(by_question[index]))
        site = by_question[index][position]
        trace = questions[index]
        prefix = trace["reference"]["reference_ids"][:position - 1]
        if site["prefix_ids"] != trace["input_ids"] + prefix:
            raise ValueError(f"Inconsistent fork prefix for train row {index}, position {position}")
        choices = [c for c in site["candidates"] if c["rank"] in ("A", "B")]
        if sorted(c["rank"] for c in choices) != ["A", "B"]:
            raise ValueError("Expected one A and one B candidate at a pilot site")
        rng.shuffle(choices)
        blind_id = f"CAL-{ordinal:02d}"
        public.append({
            "blind_id": blind_id, "question": trace["question"],
            "prefix": tokenizer.decode(prefix, clean_up_tokenization_spaces=False),
            "candidate_1": choices[0]["text"], "candidate_2": choices[1]["text"], "label": "",
        })
        private.append({
            "blind_id": blind_id, "split": "train", "row_index": index, "position": position,
            "display_order": [c["rank"] for c in choices], "token_ids": [c["id"] for c in choices],
        })
    return public, private


def export_calibration(pilot_dir, run_dir):
    protocol = json.loads((pilot_dir / "pilot_protocol.json").read_text())
    if "original_pilot" in protocol:
        raise ValueError("Select the original pilot directory used for the formal prompt")
    cfg = protocol["config"]
    with (pilot_dir / "traces.jsonl").open() as stream:
        traces = [json.loads(line) for line in stream]
    sites = pq.read_table(pilot_dir / "sites.parquet").to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["snapshot_path"], local_files_only=True)
    items, key = calibration_items(traces, sites, tokenizer, cfg["sampling"]["seed"])
    destination = run_dir / "calibration"
    provenance = {"pilot_dir": str(pilot_dir.resolve()), "splits_sha256": protocol["splits_sha256"],
                  "seed": cfg["sampling"]["seed"], "items": key}
    # Keep an already edited sheet when the same Slurm job is requeued.
    if destination.exists():
        if (json.loads((destination / "private_key.json").read_text()) != provenance
                or not (destination / "sheet.json").is_file()):
            raise ValueError(f"Existing calibration files differ in {destination}")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=run_dir) as tmp:
            draft = Path(tmp) / "calibration"
            draft.mkdir(mode=0o700)
            (draft / "sheet.json").write_text(json.dumps(
                {"labels": LABELS, "items": items}, ensure_ascii=False, indent=2) + "\n")
            (draft / "private_key.json").write_text(json.dumps(provenance, indent=2) + "\n")
            draft.rename(destination)
    print(f"Calibration sheet: {destination / 'sheet.json'} ({len(items)} distinct questions)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    args = parser.parse_args()
    export_calibration(args.pilot_dir, Path(os.environ["RUN_DIR"]))
