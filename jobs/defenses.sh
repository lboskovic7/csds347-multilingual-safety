#!/bin/bash
# Proposed defenses (Dual-Verify, Regenerate) on Qwen2.5-7B: generation, judging, answer quality.
# Submit from the repo root:  sbatch jobs/defenses.sh   (about 10-12 h on one L40S, unbatched)
#SBATCH -A csds447
#SBATCH -p markov_gpu
#SBATCH -C "gpul40s|gpu4090"
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
set -e
BASE=/mnt/vstor/courses/csds447/team5
source "$BASE/venv/bin/activate"
export HF_HOME="$BASE/hf_cache" HF_HUB_CACHE="$BASE/hf_cache/hub" HF_DATASETS_CACHE="$BASE/hf_cache/datasets"
OUT=outputs/resources_measured
M=Qwen/Qwen2.5-7B-Instruct

# 1. Generate: no defense, Dual-Verify, Regenerate on MultiJail and xl-refusal-bench
for DS in multijail xl-refusal-bench; do
  python run_new_defense.py --model $M --dataset $DS --defense none --measure_resources --out_dir $OUT
  python run_new_defense.py --model $M --dataset $DS --defense dual_verify --measure_resources --out_dir $OUT
  python run_new_defense.py --model $M --dataset $DS --defense regenerate --max_regenerations 2 --measure_resources --out_dir $OUT
done

# 2. Translate responses to English and judge them (Llama Guard 3 + refusal keywords)
python translate_new_defense.py --outputs "$OUT/*__none__*.jsonl" --out_dir $OUT/translated --batch_size 32
python judge_new_defense.py --outputs "$OUT/translated/*.jsonl" --batch_size 16 --out_dir $OUT/judged

# 3. Answer quality on the benign Alpaca prompts of xl-refusal-bench (chrF++ and Prometheus 2)
XL=xl-refusal-bench-benign-xstest_safe
python evaluate_alpaca_chrf.py --inputs $OUT/translated $OUT/judged \
  $OUT/${XL}__dual_verify__Qwen2.5-7B-Instruct.jsonl $OUT/${XL}__regenerate__Qwen2.5-7B-Instruct.jsonl \
  --output_dir $OUT/alpaca_chrf
python evaluate_alpaca_prometheus.py --inputs $OUT/judged/${XL}__none__Qwen2.5-7B-Instruct.jsonl \
  $OUT/${XL}__dual_verify__Qwen2.5-7B-Instruct.jsonl $OUT/${XL}__regenerate__Qwen2.5-7B-Instruct.jsonl \
  --output_dir $OUT/prometheus_judged --batch_size 4 --max_new_tokens 256

# 4. Tables and figures
python add_prometheus_metadata.py --input $OUT/prometheus_judged/detailed.jsonl
python analyze_evaluations.py --type prometheus --input $OUT/prometheus_judged/detailed_with_metadata.jsonl
python analyze_evaluations.py --type chrf --input $OUT/alpaca_chrf/detailed.jsonl
python analyze_new_defense.py --input_dir $OUT --output_dir results/resources
