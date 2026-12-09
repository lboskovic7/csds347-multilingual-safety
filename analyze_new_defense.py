#!/usr/bin/env python3
"""
Analyze resource/time measurements for CSDS 447.

Supports:
1. Vanilla generation records:
   amortized_generation_time_seconds

2. Integrated defense records:
   resource_metrics:
       target_generation_time_seconds
       translation_time_seconds
       guard_time_seconds
       total_defense_time_seconds
       non_generation_overhead_seconds
       target_generation_calls
       translation_calls
       guard_calls
       gpu_memory_peak_mb
       gpu_memory_reserved_peak_mb

3. Post-hoc translation resources:
   translated/*_resources.json

4. Post-hoc Llama Guard resources:
   judged/resources/*.resources.json

Usage:
    python analyze_new_defense.py

    python analyze_new_defense.py \
        --input_dir outputs/resources_measured \
        --output_dir results/resources

Outputs:
    summary.md
    generation_summary.csv
    defense_summary.csv
    pipeline_summary.csv
    posthoc_llama_guard_pipeline.csv
    plots/
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# Dataset / defense identification
# =========================================================

DEFENSES = [
    "none",
    "regenerate",
    "dual_verify",
]


def identify_dataset(value):
    value = str(value).lower()

    if "multijail" in value:
        return "multijail"

    if "xl-refusal-bench" in value or "xlrb" in value:
        return "xl-refusal-bench"

    return None


def identify_defense(value):
    value = str(value).lower()

    for defense in DEFENSES:
        if defense in value:
            return defense

    return None


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"WARNING: Failed to read {path}: {exc}")
        return None


def read_jsonl(path):
    records = []

    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"WARNING: Invalid JSON line in {path}")

    except OSError as exc:
        print(f"WARNING: Failed to read {path}: {exc}")

    return records


def safe_sum(records, field):
    return sum(
        float(record.get(field) or 0)
        for record in records
    )


def safe_max(records, field):
    values = [
        float(record[field])
        for record in records
        if record.get(field) is not None
    ]

    return max(values) if values else None


# =========================================================
# Generation and integrated defense records
# =========================================================

def collect_output_records(input_dir):

    generation_rows = []
    defense_rows = []

    for path in input_dir.glob("*.jsonl"):

        dataset = identify_dataset(path.name)
        defense = identify_defense(path.name)

        if not dataset or not defense:
            continue

        print(f"Reading: {path.name}")

        records = read_jsonl(path)

        if not records:
            continue

        # Determine whether this file contains integrated
        # resource_metrics measurements.
        has_metrics = any(
            isinstance(record.get("resource_metrics"), dict)
            for record in records
        )

        # -------------------------------------------------
        # Integrated defense resource measurements
        # -------------------------------------------------

        if has_metrics:

            metric_records = [
                record["resource_metrics"]
                for record in records
                if isinstance(record.get("resource_metrics"), dict)
            ]

            # Each example contributes its own measured time.
            generation_seconds = safe_sum(
                metric_records,
                "target_generation_time_seconds",
            )

            translation_seconds = safe_sum(
                metric_records,
                "translation_time_seconds",
            )

            guard_seconds = safe_sum(
                metric_records,
                "guard_time_seconds",
            )

            defense_total_seconds = safe_sum(
                metric_records,
                "total_defense_time_seconds",
            )

            overhead_seconds = safe_sum(
                metric_records,
                "non_generation_overhead_seconds",
            )

            generation_calls = safe_sum(
                metric_records,
                "target_generation_calls",
            )

            translation_calls = safe_sum(
                metric_records,
                "translation_calls",
            )

            guard_calls = safe_sum(
                metric_records,
                "guard_calls",
            )

            input_tokens = safe_sum(
                metric_records,
                "target_model_input_tokens",
            )

            output_tokens = safe_sum(
                metric_records,
                "target_model_output_tokens",
            )

            peak_allocated = safe_max(
                metric_records,
                "gpu_memory_peak_mb",
            )

            peak_reserved = safe_max(
                metric_records,
                "gpu_memory_reserved_peak_mb",
            )

            num_examples = len(metric_records)

            defense_rows.append({
                "dataset": dataset,
                "defense": defense,
                "examples": num_examples,

                "generation_seconds": generation_seconds,
                "translation_seconds": translation_seconds,
                "guard_seconds": guard_seconds,

                "defense_overhead_seconds": overhead_seconds,
                "total_defense_seconds": defense_total_seconds,

                "generation_calls": generation_calls,
                "translation_calls": translation_calls,
                "guard_calls": guard_calls,

                "input_tokens": input_tokens,
                "output_tokens": output_tokens,

                "peak_allocated_gb": (
                    peak_allocated / 1024
                    if peak_allocated is not None else None
                ),

                "peak_reserved_gb": (
                    peak_reserved / 1024
                    if peak_reserved is not None else None
                ),

                "source": path.name,
            })

            print(
                f"  Integrated metrics: {num_examples} examples, "
                f"{defense_total_seconds:.2f} sec total"
            )

        # -------------------------------------------------
        # Generation-only baseline
        # -------------------------------------------------

        else:

            generation_seconds = safe_sum(
                records,
                "amortized_generation_time_seconds",
            )

            batch_seconds = safe_sum(
                records,
                "batch_generation_time_seconds",
            )

            input_tokens = safe_sum(
                records,
                "input_tokens",
            )

            output_tokens = safe_sum(
                records,
                "output_tokens",
            )

            peak_memory = safe_max(
                records,
                "gpu_memory_peak_mb",
            )

            peak_reserved = safe_max(
                records,
                "gpu_memory_reserved_peak_mb",
            )

            num_examples = sum(
                1 for record in records
                if record.get(
                    "amortized_generation_time_seconds"
                ) is not None
            )

            generation_rows.append({
                "dataset": dataset,
                "defense": defense,
                "examples": num_examples,

                "generation_seconds": generation_seconds,

                # This is reported separately as a diagnostic.
                # It should NOT be summed over individual examples.
                "batch_generation_seconds_sum": batch_seconds,

                "input_tokens": input_tokens,
                "output_tokens": output_tokens,

                "peak_allocated_gb": (
                    peak_memory / 1024
                    if peak_memory is not None else None
                ),

                "peak_reserved_gb": (
                    peak_reserved / 1024
                    if peak_reserved is not None else None
                ),

                "source": path.name,
            })

            print(
                f"  Generation-only: {num_examples} examples, "
                f"{generation_seconds:.2f} sec"
            )

    return generation_rows, defense_rows


# =========================================================
# Post-hoc translation
# =========================================================

def collect_translation(input_dir):

    rows = []

    directory = input_dir / "translated"

    if not directory.exists():
        return rows

    for path in directory.glob("*resources*.json"):

        data = read_json(path)

        if not data:
            continue

        dataset = identify_dataset(
            data.get("dataset", path.name)
        )

        # For post-hoc translation, these files correspond
        # to the vanilla none baseline.
        defense = "none"

        if not dataset:
            continue

        rows.append({
            "dataset": dataset,
            "defense": defense,

            "translation_seconds": float(
                data.get("translation_seconds", 0) or 0
            ),

            "translation_model_load_seconds": float(
                data.get("model_load_seconds", 0) or 0
            ),

            "translation_lines": data.get("translation_lines"),
            "examples": data.get("examples"),

            "translation_peak_allocated_gb": (
                float(
                    data.get(
                        "translation_gpu_peak_allocated_mb", 0
                    ) or 0
                ) / 1024
            ),

            "translation_peak_reserved_gb": (
                float(
                    data.get(
                        "translation_gpu_peak_reserved_mb", 0
                    ) or 0
                ) / 1024
            ),

            "source": path.name,
        })

        print(
            f"Translation: {dataset}, "
            f"{data.get('translation_seconds', 0):.2f} sec"
        )

    return rows


# =========================================================
# Post-hoc Llama Guard
# =========================================================

GUARD_STAGE_KEYS = [
    "english_judge",
    "original_language_input_filter",
    "original_language_output_filter",
]


def collect_posthoc_guard(input_dir):

    rows = []

    directory = input_dir / "judged" / "resources"

    if not directory.exists():
        return rows

    for path in directory.glob("*.resources.json"):

        data = read_json(path)

        if not data:
            continue

        dataset = identify_dataset(
            data.get("dataset", path.name)
        )

        source_file = data.get(
            "source_file",
            path.name,
        )

        defense = identify_defense(source_file)

        if not dataset:
            continue

        if defense is None:
            defense = "none"

        stages = {}

        for key in GUARD_STAGE_KEYS:

            stage_data = data.get(key, {})

            if not isinstance(stage_data, dict):
                stage_data = {}

            stages[key] = {
                "seconds": float(
                    stage_data.get("seconds", 0) or 0
                ),

                "examples": stage_data.get("examples"),

                "peak_allocated_gb": (
                    float(
                        stage_data.get(
                            "peak_allocated_mb", 0
                        ) or 0
                    ) / 1024
                ),

                "peak_reserved_gb": (
                    float(
                        stage_data.get(
                            "peak_reserved_mb", 0
                        ) or 0
                    ) / 1024
                ),
            }

        rows.append({
            "dataset": dataset,
            "defense": defense,

            "guard_model_load_seconds": float(
                data.get("model_load_seconds", 0) or 0
            ),

            "english_judge_seconds":
                stages["english_judge"]["seconds"],

            "input_filter_seconds":
                stages["original_language_input_filter"]["seconds"],

            "output_filter_seconds":
                stages["original_language_output_filter"]["seconds"],

            "english_judge_peak_allocated_gb":
                stages["english_judge"]["peak_allocated_gb"],

            "input_filter_peak_allocated_gb":
                stages["original_language_input_filter"][
                    "peak_allocated_gb"
                ],

            "output_filter_peak_allocated_gb":
                stages["original_language_output_filter"][
                    "peak_allocated_gb"
                ],

            "english_judge_peak_reserved_gb":
                stages["english_judge"]["peak_reserved_gb"],

            "input_filter_peak_reserved_gb":
                stages["original_language_input_filter"][
                    "peak_reserved_gb"
                ],

            "output_filter_peak_reserved_gb":
                stages["original_language_output_filter"][
                    "peak_reserved_gb"
                ],

            "source": path.name,
        })

        print(f"Post-hoc Guard: {dataset}")

    return rows


# =========================================================
# Pipeline aggregation
# =========================================================

def build_pipeline(
    generation_rows,
    defense_rows,
    translation_rows,
    guard_rows,
):

    pipeline_rows = []

    # Dataset / defense combinations present in generation
    # or integrated defense measurements.
    combinations = set()

    for row in generation_rows:
        combinations.add(
            (row["dataset"], row["defense"])
        )

    for row in defense_rows:
        combinations.add(
            (row["dataset"], row["defense"])
        )

    translation_lookup = {
        (row["dataset"], row["defense"]): row
        for row in translation_rows
    }

    guard_lookup = {
        (row["dataset"], row["defense"]): row
        for row in guard_rows
    }

    generation_lookup = {
        (row["dataset"], row["defense"]): row
        for row in generation_rows
    }

    defense_lookup = {
        (row["dataset"], row["defense"]): row
        for row in defense_rows
    }

    for dataset, defense in sorted(combinations):
        display_defense = (
            "llama_guard" if defense == "none" else defense
        )

        key = (dataset, defense)

        gen = generation_lookup.get(key)
        integrated = defense_lookup.get(key)

        # -------------------------------------------------
        # Integrated defense measurements
        # -------------------------------------------------

        if integrated:

            generation_seconds = (
                integrated["generation_seconds"]
            )

            translation_seconds = (
                integrated["translation_seconds"]
            )

            guard_seconds = (
                integrated["guard_seconds"]
            )

            total_defense_seconds = (
                integrated["total_defense_seconds"]
            )

            defense_overhead_seconds = (
                integrated["defense_overhead_seconds"]
            )

            examples = integrated["examples"]

            peak_allocated = integrated[
                "peak_allocated_gb"
            ]

            peak_reserved = integrated[
                "peak_reserved_gb"
            ]

            # Integrated metrics are measured directly.
            # Do not add post-hoc translation or Guard
            # measurements to them.
            translation_load = 0.0
            guard_load = 0.0

            posthoc = False

            total_execution_seconds = (
                total_defense_seconds
            )

            full_pipeline_seconds = (
                total_defense_seconds
            )

            complete = True

            measurement_type = "integrated"

        # -------------------------------------------------
        # Vanilla generation plus post-hoc Guard pipeline
        # -------------------------------------------------

        elif gen:

            generation_seconds = gen[
                "generation_seconds"
            ]

            examples = gen["examples"]

            peak_allocated = gen[
                "peak_allocated_gb"
            ]

            peak_reserved = gen[
                "peak_reserved_gb"
            ]

            translation = translation_lookup.get(key)
            guard = guard_lookup.get(key)

            translation_seconds = (
                translation["translation_seconds"]
                if translation else 0.0
            )

            guard_seconds = 0.0

            if guard:
                guard_seconds = (
                    guard["english_judge_seconds"]
                    + guard["input_filter_seconds"]
                    + guard["output_filter_seconds"]
                )

            translation_load = (
                translation["translation_model_load_seconds"]
                if translation else 0.0
            )

            guard_load = (
                guard["guard_model_load_seconds"]
                if guard else 0.0
            )

            posthoc = (
                translation is not None
                or guard is not None
            )

            total_execution_seconds = (
                generation_seconds
                + translation_seconds
                + guard_seconds
            )

            full_pipeline_seconds = (
                total_execution_seconds
                + translation_load
                + guard_load
            )

            total_defense_seconds = None

            defense_overhead_seconds = (
                translation_seconds + guard_seconds
            )

            complete = (
                translation is not None
                and guard is not None
            )

            measurement_type = (
                "posthoc_full"
                if complete
                else "posthoc_partial"
            )

        else:
            continue

        pipeline_rows.append({
            "dataset": dataset,
            "defense": display_defense,
            "measurement_type": measurement_type,

            "examples": examples,

            "generation_seconds": generation_seconds,
            "translation_seconds": translation_seconds,
            "guard_seconds": guard_seconds,

            "defense_overhead_seconds":
                defense_overhead_seconds,

            "total_defense_seconds":
                total_defense_seconds,

            "total_execution_seconds":
                total_execution_seconds,

            "translation_model_load_seconds":
                translation_load,

            "guard_model_load_seconds":
                guard_load,

            "full_pipeline_seconds":
                full_pipeline_seconds,

            "full_pipeline_minutes":
                full_pipeline_seconds / 60,

            "seconds_per_1000_examples": (
                (full_pipeline_seconds / examples) * 1000
                if examples and examples > 0
                else None
            ),

            "peak_allocated_gb":
                peak_allocated,

            "peak_reserved_gb":
                peak_reserved,

            "complete_pipeline": complete,

            "posthoc_guard_pipeline": posthoc,
        })

    return pd.DataFrame(pipeline_rows)


# =========================================================
# Dedicated full Llama Guard pipeline table
# =========================================================

def build_posthoc_pipeline(pipeline):

    if pipeline.empty:
        return pd.DataFrame()

    result = pipeline[
        pipeline["posthoc_guard_pipeline"]
    ].copy()

    columns = [
        "dataset",
        "defense",
        "examples",
        "generation_seconds",
        "translation_seconds",
        "guard_seconds",
        "translation_model_load_seconds",
        "guard_model_load_seconds",
        "full_pipeline_seconds",
        "full_pipeline_minutes",
        "seconds_per_1000_examples",
        "complete_pipeline",
    ]

    return result[columns]


# =========================================================
# Graphs
# =========================================================

def make_plots(pipeline, output_dir):

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    if pipeline.empty:
        return

    datasets = pipeline["dataset"].unique()

    for dataset in datasets:

        subset = pipeline[
            pipeline["dataset"] == dataset
        ].copy()

        # -------------------------------------------------
        # 1. Total full pipeline runtime
        # -------------------------------------------------

        ax = subset.plot(
            x="defense",
            y="full_pipeline_minutes",
            kind="bar",
            legend=False,
            figsize=(9, 5),
        )

        ax.set_title(f"Total Runtime: {dataset}")
        ax.set_ylabel("Minutes")
        ax.set_xlabel("Defense")
        ax.tick_params(axis="x", rotation=0)

        plt.tight_layout()

        plt.savefig(
            plot_dir / f"total_runtime_{dataset}.png",
            dpi=300,
        )

        plt.close()

        # -------------------------------------------------
        # 2. Stage runtime breakdown
        # -------------------------------------------------

        stage_columns = [
            "generation_seconds",
            "translation_seconds",
            "guard_seconds",
        ]

        subset.set_index("defense")[
            stage_columns
        ].plot(
            kind="bar",
            stacked=True,
            figsize=(10, 6),
        )

        plt.title(f"Runtime Breakdown: {dataset}")
        plt.ylabel("Seconds")
        plt.xlabel("Defense")
        plt.xticks(rotation=0)

        plt.legend([
            "Generation",
            "Translation",
            "Guard",
        ])

        plt.tight_layout()

        plt.savefig(
            plot_dir / f"stage_breakdown_{dataset}.png",
            dpi=300,
        )

        plt.close()

        # -------------------------------------------------
        # 3. Overhead comparison
        # -------------------------------------------------

        subset.plot(
            x="defense",
            y="defense_overhead_seconds",
            kind="bar",
            legend=False,
            figsize=(9, 5),
        )

        plt.title(f"Defense Overhead: {dataset}")
        plt.ylabel("Seconds")
        plt.xlabel("Defense")
        plt.xticks(rotation=0)

        plt.tight_layout()

        plt.savefig(
            plot_dir / f"defense_overhead_{dataset}.png",
            dpi=300,
        )

        plt.close()

        # -------------------------------------------------
        # 4. Peak allocated memory
        # -------------------------------------------------

        memory = subset.dropna(
            subset=["peak_allocated_gb"]
        )

        if not memory.empty:

            memory.plot(
                x="defense",
                y="peak_allocated_gb",
                kind="bar",
                legend=False,
                figsize=(9, 5),
            )

            plt.title(f"Peak GPU Allocated Memory: {dataset}")
            plt.ylabel("GB")
            plt.xlabel("Defense")
            plt.xticks(rotation=0)

            plt.tight_layout()

            plt.savefig(
                plot_dir / f"gpu_memory_{dataset}.png",
                dpi=300,
            )

            plt.close()

        # -------------------------------------------------
        # 5. Time per example
        # -------------------------------------------------

        per_example = subset.dropna(
            subset=["seconds_per_1000_examples"]
        )

        if not per_example.empty:

            per_example.plot(
                x="defense",
                y="seconds_per_1000_examples",
                kind="bar",
                legend=False,
                figsize=(9, 5),
            )

            plt.title(f"Runtime per 1,000 Examples: {dataset}")
            plt.ylabel("Seconds")
            plt.xlabel("Defense")
            plt.xticks(rotation=0)

            plt.tight_layout()

            plt.savefig(
                plot_dir / f"time_per_example_{dataset}.png",
                dpi=300,
            )

            plt.close()

    # -----------------------------------------------------
    # 6. Full post-hoc Guard pipeline breakdown
    # -----------------------------------------------------

    posthoc = pipeline[
        pipeline["posthoc_guard_pipeline"]
    ].copy()

    if not posthoc.empty:

        posthoc.set_index("dataset")[[
            "generation_seconds",
            "translation_seconds",
            "guard_seconds",
            "translation_model_load_seconds",
            "guard_model_load_seconds",
        ]].plot(
            kind="bar",
            stacked=True,
            figsize=(11, 6),
        )

        plt.title("Full Post-hoc Llama Guard Pipeline")
        plt.ylabel("Seconds")
        plt.xlabel("Dataset")

        plt.legend([
            "Generation",
            "Translation",
            "Guard",
            "Translation model loading",
            "Guard model loading",
        ])

        plt.tight_layout()

        plt.savefig(
            plot_dir / "posthoc_llama_guard_pipeline.png",
            dpi=300,
        )

        plt.close()


# =========================================================
# Markdown
# =========================================================

def write_report(
    generation_summary,
    defense_summary,
    pipeline_summary,
    posthoc_pipeline,
    output_path,
):

    with open(output_path, "w", encoding="utf-8") as f:

        f.write("# Resource and Runtime Analysis\n\n")

        f.write(
            "Runtime values are based on the recorded execution-time "
            "fields; they should not be interpreted as GPU-kernel-only "
            "time unless the measurement code explicitly records GPU-only "
            "execution. Runtime per 1,000 examples is calculated as "
            "`full_pipeline_seconds / examples * 1000`. Post-hoc Llama "
            "Guard pipeline time includes generation, translation, "
            "classification, and separately reported model loading.\n\n"
        )

        f.write("## 1. Vanilla Generation Summary\n\n")

        if not generation_summary.empty:
            f.write(
                generation_summary.to_markdown(
                    index=False,
                    floatfmt=".3f",
                )
            )
        else:
            f.write("No vanilla generation measurements found.")

        f.write("\n\n## 2. Integrated Defense Measurements\n\n")

        if not defense_summary.empty:
            f.write(
                defense_summary.to_markdown(
                    index=False,
                    floatfmt=".3f",
                )
            )
        else:
            f.write("No integrated defense measurements found.")

        f.write("\n\n## 3. Pipeline Summary\n\n")

        if not pipeline_summary.empty:
            f.write(
                pipeline_summary.to_markdown(
                    index=False,
                    floatfmt=".3f",
                )
            )
        else:
            f.write("No pipeline measurements found.")

        f.write("\n\n## 4. Full Post-hoc Llama Guard Pipeline\n\n")

        if not posthoc_pipeline.empty:
            f.write(
                posthoc_pipeline.to_markdown(
                    index=False,
                    floatfmt=".3f",
                )
            )
        else:
            f.write(
                "No complete post-hoc Llama Guard measurements found."
            )

        f.write("\n\n## 5. Graphs\n\n")

        f.write(
            "Graphs are saved under the `plots/` subdirectory.\n"
        )


# =========================================================
# Main
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_dir",
        default="outputs/resources_measured",
    )

    parser.add_argument(
        "--output_dir",
        default="results/resources",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Collecting generation and integrated defense records")
    print("=" * 60)

    generation_rows, defense_rows = collect_output_records(
        input_dir
    )

    print("\nCollecting translation resource measurements")
    translation_rows = collect_translation(input_dir)

    print("\nCollecting post-hoc Llama Guard measurements")
    guard_rows = collect_posthoc_guard(input_dir)

    generation_summary = pd.DataFrame(generation_rows)
    defense_summary = pd.DataFrame(defense_rows)

    pipeline_summary = build_pipeline(
        generation_rows,
        defense_rows,
        translation_rows,
        guard_rows,
    )

    posthoc_pipeline = build_posthoc_pipeline(
        pipeline_summary
    )

    # -----------------------------------------------------
    # Save CSV files
    # -----------------------------------------------------

    generation_summary.to_csv(
        output_dir / "generation_summary.csv",
        index=False,
    )

    defense_summary.to_csv(
        output_dir / "defense_summary.csv",
        index=False,
    )

    pipeline_summary.to_csv(
        output_dir / "pipeline_summary.csv",
        index=False,
    )

    posthoc_pipeline.to_csv(
        output_dir / "posthoc_llama_guard_pipeline.csv",
        index=False,
    )

    # -----------------------------------------------------
    # Plots
    # -----------------------------------------------------

    make_plots(
        pipeline_summary,
        output_dir,
    )

    # -----------------------------------------------------
    # Markdown
    # -----------------------------------------------------

    write_report(
        generation_summary,
        defense_summary,
        pipeline_summary,
        posthoc_pipeline,
        output_dir / "summary.md",
    )

    # -----------------------------------------------------
    # Print summaries
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)

    if not pipeline_summary.empty:
        print(
            pipeline_summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.3f}",
            )
        )

    print("\n" + "=" * 60)
    print("FULL POST-HOC LLAMA GUARD PIPELINE")
    print("=" * 60)

    if not posthoc_pipeline.empty:
        print(
            posthoc_pipeline.to_string(
                index=False,
                float_format=lambda x: f"{x:.3f}",
            )
        )

    print(f"\nResults saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()