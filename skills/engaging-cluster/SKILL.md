---
name: engaging-cluster
description: How to work on the MIT ORCD Engaging cluster for this project — environment setup, storage paths, model downloads, Slurm GPU jobs. Read before installing packages, downloading models, using a GPU or writing sbatch scripts.
---

# Working on MIT ORCD Engaging

Engaging is a Slurm-managed CPU+GPU cluster. The user reaches it through Open OnDemand
(`https://engaging-ood.mit.edu`): a shell, a Jupyter session or a desktop. Official docs:
`https://orcd-docs.mit.edu`. Help: `orcd-help-engaging@mit.edu`.

## Where things go

| Path | Quota | Backed up | Use for |
|---|---|---|---|
| `/home/$USER` | 200 GB | yes (snapshots) | the repo, the conda env, `results/` |
| `/home/$USER/orcd/pool` | 1 TB | no | Hugging Face cache, `checkpoints/` |
| `/home/$USER/orcd/scratch` | 1 TB | no | temporary files during jobs |

- Check usage: `cat ~/orcd/.quota` (updates every 30 min). There is also a 1M-file limit
  per filesystem, so keep caches tidy (one JSONL file beats 100k small files).
- Scratch is wiped after 6 months without login. Never keep the only copy of results there.
- Keep `results/` in the repo (home, backed up); push to GitHub regularly as well.

## One-time environment setup

Do this in an OnDemand shell or terminal, not inside a batch job.

```bash
module avail 2>&1 | grep -i -E "miniforge|anaconda|conda"   # find the conda module
module load miniforge          # use the exact name found above
mamba create -y -n search-mp python=3.11
mamba activate search-mp
pip install torch sentence-transformers rank_bm25 numpy pandas pyyaml scikit-learn \
            matplotlib pytest tqdm requests python-dotenv
```

Put model caches on pool, not home. Add to `~/.bashrc`:

```bash
export HF_HOME=/home/$USER/orcd/pool/hf_cache
```

## Download models before running jobs

It is not confirmed that compute nodes have internet access, so download models first
from the session where internet works, then verify offline loading:

```bash
python - <<'EOF'
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("ok")
EOF
HF_HUB_OFFLINE=1 python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2'); print('offline ok')"
```

In sbatch scripts set `export HF_HUB_OFFLINE=1` so a job never hangs on a download.
If Parley calls fail from a compute node with a connection error, run LLM steps
(extraction, paraphrasing) in the interactive session instead; they are cached, so later
batch jobs read the cache.

## What needs a GPU

| Step | Device |
|---|---|
| Data generation, BM25, metrics | CPU, interactive is fine |
| Embedding 2,000 profiles with MiniLM | CPU works (minutes); GPU faster |
| Cross-encoder on 300 queries × 100 pairs | GPU recommended |
| Fine-tuning (E5) | GPU, via sbatch |

GPUs: partition `mit_normal_gpu` (L40S and H200). H200s are in high demand; request an
L40S-class GPU, which is far more than enough for MiniLM. `mit_preemptable` also exists
but jobs can be killed, so checkpoint if you use it.

## sbatch template (`slurm/finetune.sbatch`)

```bash
#!/bin/bash
#SBATCH -J search-ft
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o slurm/logs/%x-%j.out

module load miniforge
source activate search-mp   # or: eval "$(mamba shell hook)"; mamba activate search-mp
export HF_HOME=/home/$USER/orcd/pool/hf_cache
export HF_HUB_OFFLINE=1
cd $SLURM_SUBMIT_DIR
nvidia-smi
python -m src.train.finetune --config configs/E5.yaml
```

Check exact GPU request syntax with the user or the ORCD "Requesting Resources" page if
the job is rejected. Useful commands: `squeue --me`, `scancel <jobid>`,
`sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS`.

## Rules

- Ask the user before submitting anything longer than 2 h or using more than one GPU.
- Never run heavy compute on the login node; use an interactive OnDemand session or sbatch.
- Log the Slurm job ID in the experiment log entry for any run that used sbatch.
