# DS 1011 NLP Final Project

At high-entropy positions in a math solution, does the distance between two candidate tokens predict how much forcing one or the other changes the distribution of final numeric answers?

The experiment uses frozen `Qwen/Qwen2.5-1.5B-Instruct` and the English `main` configuration of `openai/gsm8k`. A 20-question training-split pilot precedes the 200-question test-split experiment.

## Flatiron Rusty

The project uses a separate directory on Ceph. The `repo/` directory holds this checkout. Slurm compute nodes download Hugging Face artifacts into the sibling `cache/` directory and write logs and experiment outputs under `results/`.

## Planned files

| File | Responsibility |
| --- | --- |
| `study.yaml` | Model and dataset revisions, sampling settings, seeds, and analysis thresholds for the pilot and formal runs. |
| `requirements.txt` | Python dependencies for the Rusty environment. |
| `src/prepare.py` | Cache the model and dataset, record the environment, and save sampled question IDs and question-level folds to `splits.json`. |
| `src/traces.py` | Generate greedy reference answers, select eligible positions, and save candidate probabilities, distances, and token-pair categories to `traces.jsonl` and `sites.parquet`. |
| `src/rollouts.py` | Force a candidate at the saved prefix, sample continuations, record each row’s first EOS or truncation in `rollouts.jsonl`, and skip completed batches on restart. |
| `src/answers.py` | Locate the reference answer boundary and parse the final rollout answer using shared marker and numeric normalization rules. |
| `src/annotation.py` | Export shuffled annotation and relabeling sheets and store their private ID mappings separately. |
| `src/analysis.py` | Compute fork influence, fit the main and fixed-effects models, compare alternatives within a prefix, evaluate held-out questions, and produce tables and figures. |
| `tests/test_protocol.py` | Check token alignment, EOS handling, answer parsing, fork influence, near/far candidate ordering, and restart behavior. |
| `cluster/run.sbatch` | Run a selected stage in a Rusty Slurm allocation. |
