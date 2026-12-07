# DS 1011 NLP Final Project

At high-entropy positions in a math solution, does the distance between two candidate tokens predict how much forcing one or the other changes the distribution of final numeric answers?

The experiment uses frozen `Qwen/Qwen2.5-1.5B-Instruct` and the English `main` configuration of `openai/gsm8k`. A 20-question training-split pilot precedes the 200-question test-split experiment.

## Flatiron Rusty

The project uses a separate directory on Ceph. The `repo/` directory holds this checkout. Slurm compute nodes download Hugging Face artifacts into the sibling `cache/` directory and write logs and experiment outputs under `results/`.

### Verify the snapshots and draw the samples

After uploading the code, submit the following from the Rusty login node. This example uses the `ccn` account and the `genx` CPU partition. The job uses the project virtual environment created during the snapshot download. On its first run, pip needs network access to install the dependencies in `requirements.txt`. The model and dataset are loaded from the pinned Ceph snapshots with Hugging Face offline mode enabled.

```bash
export HW_ROOT=/mnt/ceph/users/jlei1/1011-finalpj
sbatch --account=ccn --partition=genx --output="$HW_ROOT/results/%j.log" \
  "$HW_ROOT/repo/cluster/run.sbatch" prepare
```

The job checks both Parquet splits and the two Qwen EOS IDs, then runs one CPU forward pass on the first sampled training question. A successful job writes three files under `results/<job-id>/`.

- `splits.json` records the dataset revision and the sampled questions in draw order. A question is identified by its split and zero-based Parquet row index. The pilot and formal samples use separate random streams derived from seed 1011. The 200 randomly ordered test questions cycle through folds 1 to 5, giving 40 questions per fold.
- `environment.json` records snapshot paths, software versions, the rendered training prompt and its input IDs, and the SHA-256 digest of the split manifest.
- `packages.txt` records the installed Python packages.

### Run a one-question branch check

Rusty preparation job `7633866` reported a successful CPU forward pass on training row `5950` and a `splits.json` SHA-256 of `dff1275900136ae62359e1f5c6f56f6c951723c0260ccdebd8b9a2adf4e6759e`. From the Rusty login node, submit:

```bash
export HW_ROOT=/mnt/ceph/users/jlei1/1011-finalpj
sbatch --account=ccn --partition=gpu --qos=gen --constraint='h100&rocky9' \
  --gpus=1 --output="$HW_ROOT/results/%j.log" "$HW_ROOT/repo/cluster/run.sbatch" \
  smoke --prepared "$HW_ROOT/results/7633866"
```

The job runs protocol tests, verifies the split manifest against the preparation record, and reuses the first pilot prompt. It checks greedy token IDs against the raw logits at every decoding step. At one randomly drawn eligible position, it replays the prefix independently and samples eight continuations each for A and B. With no eligible position or no parseable boundary, it records the reason in `results/<job-id>/smoke.json`. The optional `--pilot-order N` selects another pilot question in manifest order.

The log gives mismatch and termination counts. The JSON retains the prefix IDs, candidate IDs and probabilities, both generation configs and the effective new IDs through each row’s first EOS. Keep these diagnostic runs separate from pilot and formal sampling.

### Run the 20-question pilot

The A100 smoke run completed on training row 5950. To use the same GPU type, submit from the Rusty login node:

```bash
export HW_ROOT=/mnt/ceph/users/jlei1/1011-finalpj
sbatch --account=ccn --partition=gpu --qos=gen --constraint='a100&rocky9' \
  --gpus=1 --job-name=1011-pilot --output="$HW_ROOT/results/%j.log" \
  "$HW_ROOT/repo/cluster/run.sbatch" pilot --prepared "$HW_ROOT/results/7633866"
```

Each question contributes up to two positions drawn uniformly without replacement from its eligible positions. A and B get eight continuations each. C eligibility is recorded from the original logits. The pilot draws its own positions and saves each full A/B batch in `checkpoints/`. To resume an interrupted job, append `--resume-dir "$HW_ROOT/results/<original-pilot-job-id>"` to the same submission. The resumed job writes its log under its new job ID and completes the original results directory.

Read `pilot_summary.json` for per-question and pooled parsing, truncation, coverage and rollout throughput. Throughput divides effective new token counts, including EOS, by time spent on A/B batches, including sampling and parsing. `context_benchmark.json` checks the forced-token vectors from decoder block index 13 against hidden-state index 14 and times five additional two-candidate forwards after warm-up on the first selected prefix. The absolute time is specific to that prefix and GPU. Raw records are in `traces.jsonl`, `sites.parquet` and `rollouts.jsonl`.

### Retest the answer format on the same questions

The first A100 pilot verified layer 14 and measured a median extraction time of 22.9 ms per A/B pair at one prefix. The study enabled `use_d_ctx` before inspecting pilot fork effects. New selected sites store `distance_ctx_ab` alongside the primary embedding distance.

From the Rusty login node, supply the job ID of the completed 20-question pilot. If that pilot was resumed, use the ID of its original results directory.

```bash
export HW_ROOT=/mnt/ceph/users/jlei1/1011-finalpj
printf 'Original 20-question pilot job ID: '
read -r FIRST_PILOT_ID
sbatch --account=ccn --partition=gpu --qos=gen --constraint='a100&rocky9' \
  --gpus=1 --job-name=1011-format --output="$HW_ROOT/results/%j.log" \
  "$HW_ROOT/repo/cluster/run.sbatch" pilot --prepared "$HW_ROOT/results/7633866" \
  --compare-prompt-to "$HW_ROOT/results/$FIRST_PILOT_ID"
```

The retest uses `prompt_retest_instruction` and saves its effective prompt in its own protocol and trace files. It replays the original first prompt against the preparation record, checks the tokenization of the new prompt, and regenerates the reference trajectories. Each prompt can yield different eligible sites. In `prompt_comparison.json`, reference boundary coverage uses all 20 questions as its denominator. Validity and truncation use each run's actual number of rollouts. The log prints each pair of counts in original-to-retest order.

For the split-half diagnostic, run `python -m src.analysis --pilot-dir <pilot-results-directory>` on a Slurm compute node from the repository root. The command reads the recorded study decision, then splits each branch by original repeat IDs 1–4 and 5–8. A site contributes to the Pearson correlation if both halves have at least two valid answers in each branch. A null correlation denotes too few paired sites or a constant half.

### Calibrate the three semantic labels

From the Rusty login node, submit `cluster/run.sbatch calibration --pilot-dir "$HW_ROOT/results/$FIRST_PILOT_ID"` through `sbatch` in the CPU partition. The job reruns the split-half diagnostic with the range of influence estimates in each half, then exports one randomly chosen fork from each of up to eight distinct training questions. Sampling uses all selected sites from the original pilot, including sites with too few valid answers for the split-half diagnostic.

Download `results/<calibration-job-id>/calibration/sheet.json` and fill in each empty `label` using one of the three Chinese labels defined at the top. The prefix ends immediately before the fork. Candidate strings preserve leading spaces and JSON escapes such as `\n`. The private mapping stays on Rusty in `calibration/private_key.json`.

## Planned files

| File | Responsibility |
| --- | --- |
| `study.yaml` | Model and dataset revisions, sampling settings, seeds, and analysis thresholds for the pilot and formal runs. |
| `requirements.txt` | Python dependencies for the Rusty environment. |
| `src/prepare.py` | Verify cached snapshots, record the environment, and save sampled question IDs and question-level folds to `splits.json`. |
| `src/traces.py` | Generate greedy reference answers, select eligible positions, and save candidate probabilities, distances, and token-pair categories to `traces.jsonl` and `sites.parquet`. |
| `src/rollouts.py` | Force a candidate at the saved prefix, sample continuations, record each row’s first EOS or truncation in `rollouts.jsonl`, and skip completed batches on restart. |
| `src/answers.py` | Locate the reference answer boundary and parse the final rollout answer using shared marker and numeric normalization rules. |
| `src/annotation.py` | Export shuffled annotation and relabeling sheets and store their private ID mappings separately. |
| `src/analysis.py` | Compute fork influence, fit the main and fixed-effects models, compare alternatives within a prefix, evaluate held-out questions, and produce tables and figures. |
| `tests/test_protocol.py` | Check token alignment, EOS handling, answer parsing, fork influence, near/far candidate ordering, and restart behavior. |
| `cluster/run.sbatch` | Run a selected stage in a Rusty Slurm allocation. |
