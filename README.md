# DS 1011 NLP Final Project

At high-entropy positions in a math solution, does the distance between two candidate tokens predict how much forcing one or the other changes the distribution of final numeric answers?

The experiment uses frozen `Qwen/Qwen2.5-1.5B-Instruct` and the English `main` configuration of `openai/gsm8k`. A 20-question training-split pilot precedes the 200-question test-split experiment.

## Flatiron Rusty

The project uses a separate directory on Ceph. The `repo/` directory holds this checkout. Slurm compute nodes download Hugging Face artifacts into the sibling `cache/` directory and write logs and experiment outputs under `results/`.
