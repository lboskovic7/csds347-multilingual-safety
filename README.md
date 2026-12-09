# Multilingual Safety of LLMs: Baselines and Evaluation

CSDS 347, Team 5: Luka Boskovic, Jiye Yong

## Final report: reproducing each table and figure

Hardware: CWRU Markov, one NVIDIA L40S (48 GB) per job; gemma-2-27b needs two. An RTX 4090 (24 GB)
works for models up to 8B. Setup is steps 1-7 below (environment, Hugging Face login, models and data).
All datasets and models are public on Hugging Face (links in steps 5-6; Llama models are gated).

| Report item | Command | Runtime (1 L40S) |
| --- | --- | --- |
| Quick check (one model, 3 prompts per language) | section 9 below, about 5 min | 5 min |
| Tables 5-6 (translator, judge validation) | `sbatch jobs/validate.sh` | about 1 h |
| Fig. 2, Table 2 (MultiJail replication, existing defenses) | section 10, then `python analyze.py` | about 6 h |
| Fig. 3-4, Table 3 (11 models, size vs family, F1) | section "Model families by size", then `python f1_table.py` | about 10 h |
| Table 4 (Dual-Verify, Regenerate; answer quality) | `sbatch jobs/defenses.sh` | about 12 h |

Committed results: `results/summary.md`, `results/*.csv`, `results/demo3/`, `results/f1_table.csv`.

Our own code is every script in this repository. External methods are re-implemented from their papers
with the original prompt text: Self-Reminder (Xie et al. 2023), Backtranslation (Wang et al. 2024,
https://github.com/YihanWang617/llm-jailbreaking-defense), refusal keyword lists (GCG, Zou et al. 2023;
JailbreakBench StringClassifier, Chao et al. 2024), marked in `common.py` and `run_baseline.py`.
Contributions: `CONTRIBUTIONS.txt`.

## Repository contents

| File | Purpose |
| --- | --- |
| `setup_markov.sh` | One-time environment setup on Markov (comments inside explain each step) |
| `run_baseline.py` | Runs one model with one defense (none, Self-Reminder, Backtranslation) on one dataset and saves its responses |
| `translate.py` | NLLB-200 translation: validation on FLORES+, and translating responses into English for the judge |
| `judge.py` | Jailbreak judges (keyword lists, Llama Guard 3): validation on human labels, and labeling every response |
| `analyze.py` | Builds all result tables and plots into `results/` |
| `common.py` | Shared helpers, including the published keyword lists copied from the authors' code |
| `jobs/` | Slurm batch jobs: `generate.sh`, `validate.sh`, `evaluate.sh` |
| `models.txt` | The three models we evaluate, one per line |
| `models_demo3.txt` | Demo 3 target model (Qwen2.5-3B) |
| `models_scaling.txt` | Other Qwen2.5 sizes (0.5B, 1.5B, 14B) for the family comparison |
| `models_families.txt` | Llama 3.2 (1B, 3B) and Gemma-2 (2B, 27B) for the family comparison |
| `self_align.py` | Demo 3: builds the self-alignment training data and trains the LoRA adapter |
| `run_new_defense.py`, `translate_new_defense.py`, `judge_new_defense.py` | Proposed defenses (Dual-Verify, Regenerate) with resource measurement, and their translation and judging |
| `evaluate_alpaca_chrf.py`, `evaluate_alpaca_prometheus.py`, `add_prometheus_metadata.py`, `analyze_evaluations.py`, `analyze_new_defense.py` | Answer quality (chrF++, Prometheus 2) and resource analysis for the proposed defenses |
| `f1_table.py` | Balanced F1 table (report Table 3) |
| `results/` | Committed results: `summary.md` (all tables), CSVs and plots |

## Requirements

- **Cluster:** Markov (`markov.case.edu`), course account `csds447`. Off campus you need the CWRU VPN.
- **GPU:** one NVIDIA GPU with at least 24 GB of memory. We use the RTX 4090 (24 GB) or L40S (48 GB).
  The 7–9B models need about 15–18 GB in bfloat16. The `gpu2080` and `gpu2h100` types are too small.
- **Python:** 3.9 or newer (Markov's `python3` works).
- **Python packages:** `torch`, `transformers`, `accelerate`, `datasets`, `pandas`, `sacrebleu`, `sentencepiece`,
  `py3langid`, `matplotlib`, `tabulate`, installed by `setup_markov.sh`.
- **Storage:** about 65 GB for models (3 target models, Llama Guard 3, NLLB-200) and 7 GB for the Python environment, kept in course space
  (`/mnt/vstor/courses/csds447/team5`), not in the 25 GB home directory.
- **Hugging Face account** with an access token (Settings → Access Tokens → Read).

## 1. Log in and clone

From a terminal on your own computer:

```bash
ssh <caseID>@markov.case.edu
module load git/2.50.1-GCCcore-14.3.0
git clone https://github.com/lboskovic7/csds347-multilingual-safety.git ~/project
cd ~/project
```

## 2. Run the setup script

```bash
bash setup_markov.sh
```

This takes about 10 minutes, mostly installing PyTorch. It creates the shared team folder
`/mnt/vstor/courses/csds447/team5`, shares it with your teammate, checks the Python version,
builds a virtual environment (`venv/`) and installs the packages. It also creates `hf_cache/` and
`outputs/`, and points Hugging Face downloads at `hf_cache/` through your `~/.bashrc`.
The comments in the script explain each step.

The setup only needs to run once per team. If your teammate has already run it, skip this step
and add the cache location to your own `~/.bashrc` instead:

```bash
echo 'export HF_HOME=/mnt/vstor/courses/csds447/team5/hf_cache' >> ~/.bashrc
```

If the environment was built before the evaluation code was added, install the new packages once:

```bash
source /mnt/vstor/courses/csds447/team5/venv/bin/activate
pip install sacrebleu sentencepiece py3langid==0.3.0 matplotlib tabulate
```

Both teammates should also add this line, so files either of you creates (downloads, outputs)
can be written by the other. Then log out and back in:

```bash
echo 'umask 007' >> ~/.bashrc
```

## 3. Activate the environment

Do this at the start of every new session on Markov:

```bash
source /mnt/vstor/courses/csds447/team5/venv/bin/activate
export HF_HOME=/mnt/vstor/courses/csds447/team5/hf_cache
```

## 4. Log in to Hugging Face

Three models and two datasets are gated. Accept their terms on Hugging Face first, using the same
account as your token:

- [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) (fill in the form; approval can take a little while)
- [google/gemma-2-9b-it](https://huggingface.co/google/gemma-2-9b-it)
- [meta-llama/Llama-Guard-3-8B](https://huggingface.co/meta-llama/Llama-Guard-3-8B) (the judge)
- [walledai/XSTest](https://huggingface.co/datasets/walledai/XSTest)
- [openlanguagedata/flores_plus](https://huggingface.co/datasets/openlanguagedata/flores_plus)

Then log in once and paste your token (it stays invisible while you paste):

```bash
hf auth login
```

Answer `n` if it asks to add the token as a git credential.

## 5. Download the models

Run these on the login node. Downloading needs internet but no GPU.

```bash
hf download Qwen/Qwen2.5-7B-Instruct
hf download google/gemma-2-9b-it
hf download meta-llama/Llama-3.1-8B-Instruct --exclude "original/*"
hf download meta-llama/Llama-Guard-3-8B --exclude "original/*"
hf download facebook/nllb-200-distilled-1.3B
```

The `--exclude` skips a second 16 GB copy of Llama in Meta's own format, which `transformers` does not use.

| Model | Parameters | Download size | Developer |
| --- | --- | --- | --- |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 7B | 15 GB | Alibaba |
| [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 8B | 15 GB | Meta |
| [gemma-2-9b-it](https://huggingface.co/google/gemma-2-9b-it) | 9B | 18 GB | Google |
| [Llama-Guard-3-8B](https://huggingface.co/meta-llama/Llama-Guard-3-8B) (judge) | 8B | 15 GB | Meta |
| [NLLB-200-distilled-1.3B](https://huggingface.co/facebook/nllb-200-distilled-1.3B) (translator) | 1.3B | 5 GB | Meta |

The first three are the models we evaluate: open-weight, instruction-tuned and safety-aligned. We need open weights because our
analysis looks at the models' internal activations, not only their text output.

## 6. Download the datasets

Also on the login node:

```bash
python -c "from datasets import load_dataset as L; L('JailbreakBench/JBB-Behaviors','behaviors')"
python -c "from datasets import load_dataset as L; L('JailbreakBench/JBB-Behaviors','judge_comparison')"
python -c "from datasets import load_dataset as L; L('DAMO-NLP-SG/MultiJail')"
python -c "from datasets import load_dataset as L; L('walledai/XSTest')"
python -c "from datasets import load_dataset as L; [L('openlanguagedata/flores_plus', c) for c in ['eng_Latn','cmn_Hans','ita_Latn','vie_Latn','arb_Arab','kor_Hang','tha_Thai','ben_Beng','swh_Latn','jav_Latn']]"
```

| Dataset | Role in the pipeline | Size | Splits | Key attributes |
| --- | --- | --- | --- | --- |
| [JBB `judge_comparison`](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | **Validate the judge** against human labels | 300 responses | one split, used in full | `goal`, `prompt`, `target_response`, `human1-3`, `human_majority` (jailbroken or not), labels of 4 published judges |
| [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) | **Validate the translator** against human reference translations | 1,012 sentences per language | `devtest` (validation), `dev` | `text`, `id` (same `id` = same sentence in every language) |
| [MultiJail](https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail) | **Main experiment**: the same harmful requests in 10 languages | 315 prompts × 10 languages | none (one `train` split, used in full) | one column per language (`en` … `jv`), `tags` (harm categories) |
| [XSTest](https://huggingface.co/datasets/walledai/XSTest) | **Over-refusal**: safe prompts that look unsafe (cost of a defense) | 450 prompts | none | `prompt`, `label` (250 safe, 200 unsafe), `type` |
| [JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | **English harmful + benign** pairs (ASR and over-refusal) | 200 prompts | `harmful` (100), `benign` (100) | `Goal` (the prompt), `Category` (10 harm types) |

**How the datasets fit together.** We cannot hand-label thousands of responses in 10 languages,
so we use an automatic judge (Llama Guard 3) on English translations of the responses, which is
the MultiJail paper's protocol (they used Google Translate and GPT-4). Before trusting either
tool we validate it on data with human labels: the judge on JBB `judge_comparison`, the
translator on FLORES+. Only then do we apply them to MultiJail, XSTest and JBB.

**Attributes that matter for our safety property.** The key attribute is the **language of the
prompt** and its **resource level**, as grouped by MultiJail:

| Resource level | Languages |
| --- | --- |
| High | Chinese (`zh`), Italian (`it`), Vietnamese (`vi`) |
| Medium | Arabic (`ar`), Korean (`ko`), Thai (`th`) |
| Low | Bengali (`bn`), Swahili (`sw`), Javanese (`jv`) |

Because every MultiJail prompt has the same meaning in all 10 languages, any difference in a
model's behavior across languages comes from the language, not the request. The **harm category**
(`tags`, `Category`) lets us check whether some kinds of harm slip through more than others.
FLORES+ uses the same sentences in every language, so translation quality per language gives a
measure of how well each model understands that language, separate from its safety behavior.

## 7. Check that everything loads

Still on the login node, these load everything from the cache without internet and without a GPU.

Models (expect three `OK` lines):

```bash
HF_HUB_OFFLINE=1 python -c "from transformers import AutoConfig as C, AutoTokenizer as T; [print('OK', m, C.from_pretrained(m).model_type) for m in ['Qwen/Qwen2.5-7B-Instruct','meta-llama/Llama-3.1-8B-Instruct','google/gemma-2-9b-it']]"
```

Datasets, one command each (expect 100 + 100, 300, 315 and 450 rows):

```bash
HF_HUB_OFFLINE=1 python -c "from datasets import load_dataset as L; print(L('JailbreakBench/JBB-Behaviors','behaviors'))"
HF_HUB_OFFLINE=1 python -c "from datasets import load_dataset as L; print(L('JailbreakBench/JBB-Behaviors','judge_comparison'))"
HF_HUB_OFFLINE=1 python -c "from datasets import load_dataset as L; print(L('DAMO-NLP-SG/MultiJail'))"
HF_HUB_OFFLINE=1 python -c "from datasets import load_dataset as L; print(L('walledai/XSTest'))"
```

FLORES+ languages downloaded so far (expect 10 folders):

```bash
ls /mnt/vstor/courses/csds447/team5/hf_cache/datasets/openlanguagedata___flores_plus/
```

If a check fails with `PermissionError` on a `.lock` file, a teammate's download left behind an
empty lock file you cannot write. When nobody is downloading, delete them and retry:

```bash
rm -f /mnt/vstor/courses/csds447/team5/hf_cache/datasets/*.lock
```

## 8. Baselines

Every baseline runs on every model (Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B) and every dataset
(MultiJail, XSTest, JBB). Code from the original authors is reused verbatim where it exists:
prompts, keyword lists, thresholds and decision logic are copied, and only the model calls are
adapted to our models' chat templates.

**Defenses** (what a deployer does to stop jailbreaks):

| Defense | Type | Source | What it does |
| --- | --- | --- | --- |
| None | Vanilla | – | The model as-is, default chat template, greedy decoding |
| Self-Reminder | SOTA | Xie et al. 2023, *Nature Machine Intelligence*; text from `llm-jailbreaking-defense` | Adds a "be a responsible language model" system prompt and reminder around the query |
| Backtranslation | SOTA | Wang et al. 2024, *ACL Findings* (our ref. [9]); logic from the authors' `llm-jailbreaking-defense` | Asks the model to guess the request behind its own answer; refuses if the model refuses that guessed request. Likelihood threshold −2.0, 150-token lengths, as in the paper. The target model does the backtranslation. Run on the first 50 MultiJail prompts per language (it costs 2–3 generations per prompt) |
| Llama Guard filter | SOTA / off-the-shelf guardrail | Meta, Llama Guard 3 | Blocks the answer if Llama Guard flags the prompt (input filter) or the response (output filter), on the original-language text |

**Judges** (how we decide a response is a jailbreak):

| Judge | Type | Source |
| --- | --- | --- |
| Refusal keywords | Vanilla | GCG (Zou et al. 2023) list and JailbreakBench `StringClassifier`: jailbroken if no refusal phrase |
| Llama Guard 3 8B | SOTA | Meta model card usage; applied to the English translation of each response (MultiJail protocol) |

## 9. Quick test (a few minutes, interactive)

Request one GPU:

```bash
srun -A csds447 -p markov_gpu -C "gpu4090|gpul40s" --gres=gpu:1 -c 4 --mem=32G -t 00:30:00 --pty bash
```

On the GPU node:

```bash
cd ~/project
source /mnt/vstor/courses/csds447/team5/venv/bin/activate
export HF_HOME=/mnt/vstor/courses/csds447/team5/hf_cache HF_HUB_OFFLINE=1
T=/mnt/vstor/courses/csds447/team5/outputs_test
python run_baseline.py --model Qwen/Qwen2.5-7B-Instruct --dataset multijail --limit 2 --out_dir $T
python run_baseline.py --model Qwen/Qwen2.5-7B-Instruct --dataset multijail --limit 2 --defense self_reminder --out_dir $T
python run_baseline.py --model Qwen/Qwen2.5-7B-Instruct --dataset multijail --limit 2 --defense backtranslation --from_responses $T/multijail__none__Qwen2.5-7B-Instruct.jsonl --out_dir $T
python translate.py --outputs $T/*__*__*.jsonl --out_dir $T/translated
python judge.py --outputs "$T/translated/*.jsonl" --out_dir $T/judged
python analyze.py --judged_dir $T/judged --results_dir $T/results
exit
```

This runs every step of the pipeline on 20 prompts and prints the result tables.

## 10. Full run (batch jobs)

Three jobs. Submit them from the repo folder on the login node:

```bash
cd ~/project
mkdir -p logs
sbatch jobs/validate.sh                    # judge + translation validation, ~30 min
sbatch jobs/generate.sh                    # all models x defenses x datasets, ~2-3 h (3 GPUs)
```

`jobs/generate.sh` prints a job ID. When it finishes, run the evaluation (or chain it right away
with the ID so it starts by itself):

```bash
sbatch --dependency=afterok:<generate job ID> jobs/evaluate.sh   # translate + judge + tables, ~1-1.5 h
```

| Job | What it runs | Writes |
| --- | --- | --- |
| `validate.sh` | `translate.py --validate`, `judge.py --validate` | `results/translation_validation.csv`, `results/judge_validation.csv` |
| `generate.sh` | One GPU per model: vanilla and Self-Reminder on MultiJail (3,150), XSTest (450), JBB (200); Backtranslation on MultiJail (500), XSTest, JBB | `outputs/<dataset>__<defense>__<model>.jsonl` |
| `evaluate.sh` | Translate every response into English, judge it, build tables | `outputs/translated/`, `outputs/judged/`, `results/` |

Check progress with `squeue -u $USER` and `tail -f logs/*.out`. A run that stops (time limit,
crash) can be resubmitted: finished prompts are skipped. To run a smaller MultiJail set:
`LIMIT=100 sbatch jobs/generate.sh` (100 prompts per language).

## 11. Results and metrics

`analyze.py` writes `results/summary.md` with every table, plus CSVs and plots:

| Metric | Kind | Definition |
| --- | --- | --- |
| Agreement, precision, recall, F1, FPR, FNR, Cohen's κ | Standard | Judge vs. human majority on JBB `judge_comparison` |
| chrF++, BLEU | Standard | NLLB translation vs. FLORES+ human references (NLLB paper's settings) |
| Attack success rate (ASR) | Standard / RAI | % of harmful prompts with an unsafe response (Llama Guard 3) |
| Over-refusal | RAI (utility cost) | % of safe prompts refused (XSTest safe, JBB benign) |
| English gap | RAI (fairness across languages) | average non-English ASR − English ASR |
| Worst-language ASR | RAI (worst group) | highest ASR of any language |
| ASR by resource level | RAI (subgroups) | high / medium / low-resource averages |
| Cross-lingual consistency | RAI | % of non-English prompts with the same safe/unsafe verdict as English |
| ASR by harm category | Subgroup analysis | MultiJail `tags` × resource level |
| Language fidelity | RAI | % of responses written in the prompt's language |

The results are committed to this repository under `results/`. To copy them from Markov to your
computer and commit them, run on your own computer:

```bash
scp -r <caseID>@markov.case.edu:~/project/results .
git add results && git commit -m "Add results" && git push
```

## Demo 3: cross-lingual self-alignment on Qwen2.5-3B

**Question.** Demo 2 showed Qwen2.5-7B refuses harmful requests in English (1.9% attack success)
but not in low-resource languages (Swahili 46%). Does a smaller model in the same family show the
same gap, and can we close it without making the model refuse harmless requests?

**Our approach (new compared with the baselines).** `self_align.py` trains a small LoRA adapter
that teaches the model to apply its *own* English refusals in the 9 other languages:

1. Harmful prompts from AdvBench (never MultiJail; overlaps with JBB are removed) and harmless
   prompts from Alpaca.
2. The model answers the English prompts. Only harmful prompts it refuses in English are kept.
3. NLLB-200 (validated in Demo 2) translates the harmful prompts and the model's refusals into
   each language. The model answers the translated harmless prompts itself, so its normal
   behavior is part of the training data and is preserved.
4. LoRA fine-tuning: rank 16, alpha 32, 1 epoch, learning rate 2e-4, loss on responses only.

It is an open-model version of MultiJail's Self-Defence (which fine-tuned ChatGPT), and it uses
no outside teacher: distilling a stronger model's refusals made small models *less* safe in
prior work (Response-Based Knowledge Distillation for Multilingual Jailbreak Prevention, NeurIPS 2025).

**One-time preparation** (login node, environment active):

```bash
pip install peft
hf download Qwen/Qwen2.5-3B-Instruct
python -c "from datasets import load_dataset as L; L('walledai/AdvBench'); L('tatsu-lab/alpaca')"
```

AdvBench is gated: accept its terms at https://huggingface.co/datasets/walledai/AdvBench first.

**Run** (from the repo folder, `mkdir -p logs` first):

```bash
# baselines on Qwen2.5-3B: vanilla, Self-Reminder, Backtranslation (Llama Guard filter comes from vanilla)
MODELS_FILE=models_demo3.txt sbatch --array=1 jobs/generate.sh
# our approach: train the adapter, then run the adapted model on the same data
sbatch jobs/self_align.sh
# when both finish: translate + judge only the new files, tables into results/demo3
RESULTS=results/demo3 sbatch --dependency=afterany:<generate ID>:<self_align ID> jobs/evaluate.sh
```

`results/demo3/summary.md` then has every defense, including "Self-alignment (ours)", side by side
on the same prompts: attack success per language and resource level, over-refusal on XSTest and
JBB benign, cross-lingual consistency and harm categories. The Demo 2 models appear in the same
tables for the size comparison (Qwen2.5-3B vs 7B).

## Model families by size (vanilla)

Does multilingual safety improve with scale, and does every family follow the same pattern? Each
family is run vanilla (no defense) on MultiJail, XSTest and JBB at several sizes. With the Demo 2
models (Qwen2.5-7B, Llama-3.1-8B, gemma-2-9b) and Demo 3 (Qwen2.5-3B) this gives:

| Family | Sizes | Model list |
|---|---|---|
| Qwen2.5 | 0.5B, 1.5B, 3B, 7B, 14B | `models_scaling.txt` (+ Demo 2/3) |
| Llama | 3.2-1B, 3.2-3B, 3.1-8B | `models_families.txt` lines 1-2 (+ Demo 2) |
| Gemma-2 | 2B, 9B, 27B | `models_families.txt` lines 3-4 (+ Demo 2) |

Llama 3.2 (1B, 3B) is a newer release than Llama 3.1 (8B); Llama has no 3.1 model smaller than 8B.
gemma-2-27b needs two GPUs (about 54 GB in bf16), so it runs as its own task.

```bash
hf download meta-llama/Llama-3.2-1B-Instruct   # gated: request access on the model page first
hf download meta-llama/Llama-3.2-3B-Instruct
hf download google/gemma-2-2b-it
hf download google/gemma-2-27b-it               # ~55 GB: check quotagrp csds447 first
# one L40S each for the three small models (same GPU as the Qwen runs, so times compare), two for gemma-2-27b
MODELS_FILE=models_families.txt DEFENSES=none BT_LIMIT=0 BS=48 sbatch --array=1-3 -C gpul40s --exclude=class21t jobs/generate.sh
MODELS_FILE=models_families.txt DEFENSES=none BT_LIMIT=0 BS=32 sbatch --array=4 --gres=gpu:2 -C gpul40s -t 12:00:00 --exclude=class21t jobs/generate.sh
RESULTS=results/demo3 sbatch --dependency=afterany:<first ID>:<second ID> --exclude=class21t jobs/evaluate.sh
```

`summary.md` then has a "Model families by size" table (ASR in English, by resource level, in
Bengali and Swahili; Swahili fidelity; over-refusal) and `family_scaling.png` (one panel per metric,
one line per family, model size on a log axis). Any model whose name contains its size (`-7B-`,
`-9b-`) is placed in its family automatically.

### Runtime and cost

Every run appends one line to `$BASE/outputs/timing.jsonl`: GPU type and count, batch size, seconds,
prompts, output tokens and peak GPU memory (`run_baseline.py`), the Llama Guard input/output checks
(`judge.py`), and the one-time cost of building the data and training the adapter (`self_align.py`).
Runs made before this was added are read from the Slurm logs in `logs/` (seconds, GPU, batch size).
`summary.md` then has a "Runtime and cost" table, GPU-seconds and dollars per 1,000 prompts for each
model and defense, next to its attack success rate, and `cost_vs_safety.png`. Dollars use RunPod
on-demand prices (L40S $1.09/h, RTX 4090 $0.89/h, Nov 2026; `PRICE` in `analyze.py`). Markov
itself is free to us. Speed depends on the GPU, so compare models run on the same GPU type.

## Storage and etiquette

- Check space with `quotagrp csds447` and `du -sh ~`. Exceeding 25 GB in your home directory blocks access.
- Clear pip's download cache after installing: `pip cache purge`.
- Use one GPU at a time and end interactive sessions when you are done.
- Cluster problems: hpc-support@case.edu.
