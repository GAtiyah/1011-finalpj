"""Run a one-question H100 smoke test against the saved preparation manifest."""

import argparse
import hashlib
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from src.answers import parse_answer
from src.rollouts import sample_ab, stopped_row


def reasoning_length(tokenizer, ids, text, boundary):
    # Use the original tokenization even if a token straddles the marker.
    reasoning = text[:boundary]
    for end in range(len(ids), 0, -1):
        prefix = tokenizer.decode(ids[:end], clean_up_tokenization_spaces=False)
        if reasoning.startswith(prefix):
            return end
    return 0


def select_site(steps, eligible_id, fraction, threshold, rng):
    count = math.ceil(len(steps) * fraction)
    top = sorted(steps, key=lambda step: (-step["entropy"], step["position"]))[:count]
    eligible = []
    for step in top:
        a, b, _ = step["candidates"]
        if b["probability"] >= threshold and a["id"] in eligible_id and b["id"] in eligible_id:
            eligible.append(step)
    return (rng.choice(eligible) if eligible else None), len(top), len(eligible)


def reference_trace(model, tokenizer, prompt_ids, generation):
    inputs = torch.tensor([prompt_ids], device=model.device)
    result = model.generate(
        input_ids=inputs, attention_mask=torch.ones_like(inputs),
        generation_config=generation, use_model_defaults=False,
    )
    reference, reason, eos = stopped_row(
        result.sequences[0, inputs.shape[1]:].tolist(), generation.eos_token_id,
        generation.max_new_tokens,
    )
    ids = reference if eos is None else reference[:-1]
    text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    parsed = parse_answer(text)
    length = 0 if parsed["boundary"] is None else reasoning_length(tokenizer, ids, text, parsed["boundary"])
    if len(result.logits) != len(reference):
        raise RuntimeError("The reference logits and generated tokens have different lengths")
    mismatches = []
    steps = []
    for index, raw in enumerate(result.logits):
        logits = raw[0].float()
        best = logits.argmax().item()
        if best != reference[index]:
            mismatches.append({"position": index + 1, "generated": reference[index], "argmax": best,
                               "logit_gap": (logits[best] - logits[reference[index]]).item()})
        if index >= length:
            continue
        log_p = logits.log_softmax(dim=-1)
        probs = log_p.exp()
        entropy = -torch.special.xlogy(probs, probs).sum().item()
        # Stable sorting gives the lower ID first for equal logits, as in argmax.
        top_ids = logits.argsort(descending=True, stable=True)[:3].tolist()
        candidates = [
            {"rank": rank, "id": token, "text": tokenizer.decode([token], clean_up_tokenization_spaces=False),
             "probability": probs[token].item()}
            for rank, token in zip("ABC", top_ids)
        ]
        steps.append({"position": index + 1, "entropy": entropy, "candidates": candidates})
    return {
        "reference_ids": reference, "text": text, "reasoning_length": length, **parsed,
        "stop_reason": reason, "first_eos_id": eos, "argmax_mismatches": mismatches,
        "positions_checked": len(reference),
    }, steps


@torch.inference_mode()
def run_smoke(config, prepared, order):
    manifest_bytes = (prepared / "splits.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    env = json.loads((prepared / "environment.json").read_text())
    sha = hashlib.sha256(manifest_bytes).hexdigest()
    if sha != env["splits_sha256"] or env["model"] != config["model"] or env["dataset"] != config["dataset"]:
        raise ValueError("The manifest or snapshots differ from the preparation job")
    if not 1 <= order <= len(manifest["pilot"]):
        raise ValueError("Requested pilot order is outside the manifest")
    row = manifest["pilot"][order - 1]
    if row["split"] != "train" or row["order"] != order:
        raise ValueError("Unexpected pilot split or order in the manifest")
    dataset = config["dataset"]
    path = Path(dataset["snapshot_path"]) / dataset["data_files"]["train"]
    example = load_dataset("parquet", data_files={"train": str(path)}, split="train")[row["row_index"]]
    gold = parse_answer(example["answer"])["answer"]
    if gold is None:
        raise ValueError("Could not parse the GSM8K gold number")
    snapshot = config["model"]["snapshot_path"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.bfloat16)
    model = model.eval().to("cuda")
    messages = [{"role": "user", "content": example["question"] + "\n\n" + config["prompt_instruction"]}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if order == 1 and prompt_ids != env["smoke_test"]["input_ids"]:
        raise ValueError("GPU prompt IDs differ from the CPU preparation job")

    decoding = config["decoding"]
    def make_config(name):
        return GenerationConfig(
            bos_token_id=model.generation_config.bos_token_id, **decoding["common"], **decoding[name]
        )

    greedy, sampling = make_config("reference"), make_config("rollout")
    reference, steps = reference_trace(model, tokenizer, prompt_ids, greedy)
    settings = config["sampling"]
    seed = settings["seed"]
    rng = random.Random(f"{seed}:train:{row['row_index']}:smoke-site")
    allowed = set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    threshold = settings["min_candidate_probability"]
    site, n_high, n_eligible = select_site(steps, allowed, settings["high_entropy_fraction"], threshold, rng)
    report = {
        "pilot_question": row, "question": example["question"], "gold": gold,
        "splits_sha256": sha, "snapshot": config["model"], "tokenizer_revision": config["model"]["revision"],
        "gpu": torch.cuda.get_device_name(), "dtype": str(model.dtype),
        "prompt": prompt, "input_ids": prompt_ids, "reference": reference,
        "generation": {"reference": greedy.to_dict(), "rollout": sampling.to_dict()},
        "n_high_entropy": n_high, "n_eligible": n_eligible, "site": site, "rollouts": [],
    }
    if site is None:
        report["status"] = "missing_answer_boundary" if reference["boundary"] is None else "no_eligible_site"
        return report
    pos = site["position"] - 1
    prefix = prompt_ids + reference["reference_ids"][:pos]
    tensor = torch.tensor([prefix], device=model.device)
    replay = model(tensor, logits_to_keep=1, use_cache=False).logits[0, -1].float()
    a, b, c = site["candidates"]
    vectors = model.get_input_embeddings().weight
    site.update({
        "prefix_ids": prefix, "replay_argmax": replay.argmax().item(),
        "replay_logit_gap_ab": (replay[a["id"]] - replay[b["id"]]).item(),
        "relative_position": site["position"] / reference["reasoning_length"],
        "probability_mass": a["probability"] + b["probability"],
        "log_probability_ratio": math.log(b["probability"] / a["probability"]),
        "distance_ab": 1 - F.cosine_similarity(vectors[a["id"]].float(), vectors[b["id"]].float(), dim=0).item(),
        "c_eligible": c["id"] in allowed and c["probability"] >= threshold,
    })
    report["rollouts"] = sample_ab(
        model, tokenizer, prompt_ids, reference["reference_ids"], site, sampling,
        settings["pilot_rollouts_per_branch"], seed, "train", row["row_index"], gold,
    )
    report["status"] = "sampled"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--pilot-order", type=int, default=1)
    args = parser.parse_args()
    config = yaml.safe_load(Path("study.yaml").read_text())
    report = run_smoke(config, args.prepared, args.pilot_order)
    output = Path(os.environ["RUN_DIR"]) / "smoke.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    trace = report["reference"]
    print(f"Pilot row {report['pilot_question']['row_index']} on {report['gpu']}: {report['status']}")
    print(f"Greedy argmax mismatches: {len(trace['argmax_mismatches'])}/{trace['positions_checked']}")
    print(f"Reasoning tokens: {trace['reasoning_length']}, eligible sites: {report['n_eligible']}")
    if report["site"]:
        site = report["site"]
        print(f"Position {site['position']}: A={site['candidates'][0]['id']}, replay argmax={site['replay_argmax']}")
        print("A/B row counts:", dict(Counter(r["candidate"] for r in report["rollouts"])))
        print("Stop reasons:", dict(Counter(r["stop_reason"] for r in report["rollouts"])))
        print("Valid numeric rows:", sum(r["valid"] for r in report["rollouts"]), "/", len(report["rollouts"]))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
