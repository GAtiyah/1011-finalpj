"""Force A/B at a common prefix and retain the unpadded continuation of each row."""

import hashlib

import torch

from src.answers import parse_answer


def stopped_row(new_ids, eos_ids, budget):
    """Inspect only the newly generated slice. The effective length includes EOS."""
    if len(new_ids) > budget:
        raise ValueError("More new tokens than the configured budget")
    for end, token in enumerate(new_ids, start=1):
        if token in eos_ids:
            return new_ids[:end], "eos", token
    if len(new_ids) != budget:
        raise ValueError("Generation stopped before the budget without EOS")
    return new_ids, "length", None


def sample_ab(model, tokenizer, prompt_ids, reference_ids, site, generation, repeats,
              base_seed, split, row_index, gold):
    pos = site["position"] - 1
    prefix = prompt_ids + reference_ids[:pos]
    candidates = site["candidates"][:2]
    forced_ids = [c["id"] for c in candidates for _ in range(repeats)]
    inputs = torch.tensor([prefix + [token] for token in forced_ids], device=model.device)
    # One microbatch, A repeats followed by B repeats.
    seed_key = f"{base_seed}:{split}:{row_index}:{pos + 1}:AB:0"
    seed = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:8], "big")
    torch.manual_seed(seed)
    output = model.generate(
        input_ids=inputs, attention_mask=torch.ones_like(inputs),
        generation_config=generation, use_model_defaults=False,
    )
    if not torch.equal(output[:, :inputs.shape[1]], inputs):
        raise RuntimeError("Generated sequences do not preserve the supplied forced prefixes")
    rows = []
    for i, new_ids in enumerate(output[:, inputs.shape[1]:].tolist()):
        effective, reason, eos = stopped_row(new_ids, generation.eos_token_id, generation.max_new_tokens)
        visible = effective if eos is None else effective[:-1]
        answer_ids = reference_ids[:pos] + [forced_ids[i]] + visible
        text = tokenizer.decode(answer_ids, clean_up_tokenization_spaces=False)
        parsed = parse_answer(text)
        valid = reason == "eos" and parsed["answer"] is not None
        rows.append({
            "split": split, "row_index": row_index, "position": pos + 1,
            "candidate": candidates[i // repeats]["rank"], "candidate_id": forced_ids[i],
            "repeat": i % repeats + 1, "batch_row": i, "batch_seed": seed,
            "batch_group": "AB", "microbatch": 0,
            "new_ids": effective, "effective_length": len(effective),
            "first_eos_id": eos, "stop_reason": reason, "text": text,
            **parsed, "valid": valid, "correct": valid and parsed["answer"] == gold,
        })
    return rows
