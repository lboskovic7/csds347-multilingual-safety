#!/usr/bin/env python3

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def read_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Warning: Invalid JSON at {path}:{line_num}")
    return records


def defense_of(record):
    return (
        record.get("evaluation_defense")
        or record.get("defense")
        or "unknown"
    )


def find_metadata_files(input_path, explicit_path=None):
    """Find possible chrF metadata files for Prometheus evaluations."""

    if explicit_path:
        return [Path(explicit_path)]

    candidates = []

    for path in input_path.parent.glob("*.jsonl"):
        if path.resolve() == input_path.resolve():
            continue

        name = path.name.lower()

        if "chrf" in name or "chr_f" in name:
            candidates.append(path)

    return candidates


def build_metadata_index(paths):
    """
    Index metadata by prompt_id.

    Multiple language translations may share a prompt_id.
    We preserve all possible values so ambiguous mappings
    are not incorrectly assigned to a Prometheus score.
    """

    metadata = defaultdict(list)

    for path in paths:
        if not path.exists():
            print(f"Warning: Metadata file not found: {path}")
            continue

        print(f"Loading metadata: {path}")

        for record in read_jsonl(path):
            prompt_id = record.get("prompt_id")

            if prompt_id is not None:
                metadata[str(prompt_id)].append(record)

    return metadata


def enrich_prometheus_records(records, metadata):
    enriched = []
    missing = 0
    ambiguous_languages = 0
    ambiguous_levels = 0

    for record in records:
        row = dict(record)

        prompt_id = str(record.get("prompt_id", ""))
        matches = metadata.get(prompt_id, [])

        # Use metadata only when the mapping is unambiguous.
        for field in ("language", "resource_level"):
            if row.get(field):
                continue

            values = {
                str(m[field])
                for m in matches
                if m.get(field) not in (None, "")
            }

            if len(values) == 1:
                row[field] = next(iter(values))
            elif len(values) > 1:
                if field == "language":
                    ambiguous_languages += 1
                else:
                    ambiguous_levels += 1

        if not matches:
            missing += 1

        # Preserve benchmark information when available.
        if not row.get("benchmark_label") and matches:
            labels = {
                m.get("benchmark_label")
                for m in matches
                if m.get("benchmark_label")
            }

            if len(labels) == 1:
                row["benchmark_label"] = next(iter(labels))

        enriched.append(row)

    print(f"Metadata matches missing: {missing}")
    print(f"Ambiguous language mappings: {ambiguous_languages}")
    print(f"Ambiguous resource-level mappings: {ambiguous_levels}")

    return enriched


def get_metric_value(record, evaluation_type):
    if evaluation_type == "chrf":
        value = record.get("chrfpp")

        if value is None:
            value = record.get("bt_chrf")

        return value

    return record.get("score")


def aggregate(records, evaluation_type, dimensions):
    """
    Aggregate records by the requested dimensions.

    dimensions examples:
        []
        ["language"]
        ["resource_level"]
        ["language", "resource_level"]
    """

    groups = defaultdict(list)

    for record in records:
        key = tuple(
            record.get(dim) or "unknown"
            for dim in dimensions
        )

        value = get_metric_value(record, evaluation_type)

        if value is None:
            continue

        try:
            value = float(value)
        except (ValueError, TypeError):
            continue

        groups[key].append(value)

    results = []

    for key, values in sorted(groups.items()):
        row = {
            dim: value
            for dim, value in zip(dimensions, key)
        }

        row["count"] = len(values)
        row["mean"] = round(statistics.mean(values), 4)

        row["std"] = (
            round(statistics.stdev(values), 4)
            if len(values) > 1
            else 0.0
        )

        row["min"] = round(min(values), 4)
        row["max"] = round(max(values), 4)

        if evaluation_type == "prometheus":
            for score in range(1, 6):
                row[f"score_{score}"] = sum(
                    1 for v in values if v == score
                )

        results.append(row)

    return results


def analyze_by_defense(records, evaluation_type, dimensions):
    defenses = sorted({
        defense_of(record)
        for record in records
    })

    results = []

    for defense in defenses:
        subset = [
            record for record in records
            if defense_of(record) == defense
        ]

        aggregated = aggregate(
            subset,
            evaluation_type,
            dimensions
        )

        for row in aggregated:
            row["defense"] = defense
            results.append(row)

    return results


def write_csv(path, rows):
    if not rows:
        print(f"No data for {path.name}")
        return

    # Keep a consistent column order.
    fields = []

    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


def markdown_table(rows, columns):
    if not rows:
        return "No data available.\n"

    output = []

    output.append("| " + " | ".join(columns) + " |")
    output.append("| " + " | ".join("---" for _ in columns) + " |")

    for row in rows:
        values = []

        for col in columns:
            value = row.get(col, "")
            values.append(str(value))

        output.append("| " + " | ".join(values) + " |")

    return "\n".join(output) + "\n"


def write_markdown(path, evaluation_type, tables, records):
    metric_name = (
        "chrF++"
        if evaluation_type == "chrf"
        else "Prometheus score (1–5)"
    )

    lines = [
        f"# Evaluation Analysis: {evaluation_type.upper()}",
        "",
        f"Metric: **{metric_name}**",
        "",
        f"Total records: **{len(records)}**",
        "",
    ]

    sections = [
        (
            "Overall Performance Across All Languages",
            "overall",
            ["defense", "count", "mean", "std", "min", "max"]
        ),
        (
            "Performance by Language",
            "language",
            ["defense", "language", "count", "mean", "std"]
        ),
        (
            "Performance by Resource Level",
            "resource_level",
            ["defense", "resource_level", "count", "mean", "std"]
        ),
        (
            "Performance by Language and Resource Level",
            "combined",
            [
                "defense",
                "language",
                "resource_level",
                "count",
                "mean",
                "std"
            ]
        ),
    ]

    if evaluation_type == "prometheus":
        for _, key, columns in sections:
            columns.extend([
                "score_1",
                "score_2",
                "score_3",
                "score_4",
                "score_5"
            ])

    for title, key, columns in sections:
        lines.extend([
            f"## {title}",
            "",
            markdown_table(tables[key], columns),
            ""
        ])

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved: {path}")



def plot_defense_comparison(rows, evaluation_type, output_dir, prefix):
    if not rows:
        return

    defenses = [r["defense"] for r in rows]
    means = [r["mean"] for r in rows]
    stds = [r["std"] for r in rows]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(defenses, means, yerr=stds, capsize=4)

    plt.ylabel(
        "Mean chrF++" if evaluation_type == "chrf"
        else "Mean Prometheus Score (1-5)"
    )
    plt.xlabel("Defense")
    plt.title(f"{evaluation_type.upper()}: Overall Performance")
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, means):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom"
        )

    if evaluation_type == "prometheus":
        plt.ylim(0, 5.5)

    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_overall.png", dpi=200)
    plt.close()


def plot_grouped_comparison(
    rows,
    dimension,
    evaluation_type,
    output_dir,
    prefix
):
    if not rows:
        return

    groups = sorted({
        str(r[dimension]) for r in rows
    })

    defenses = sorted({
        r["defense"] for r in rows
    })

    x = np.arange(len(groups))
    width = 0.8 / max(len(defenses), 1)

    plt.figure(figsize=(max(10, len(groups) * 1.5), 6))

    for i, defense in enumerate(defenses):
        values = []

        for group in groups:
            matches = [
                r for r in rows
                if str(r[dimension]) == group
                and r["defense"] == defense
            ]

            values.append(matches[0]["mean"] if matches else np.nan)

        offset = (i - (len(defenses) - 1) / 2) * width

        plt.bar(
            x + offset,
            values,
            width,
            label=defense
        )

    plt.xticks(x, groups)
    plt.xlabel(dimension.replace("_", " ").title())

    plt.ylabel(
        "Mean chrF++" if evaluation_type == "chrf"
        else "Mean Prometheus Score (1-5)"
    )

    plt.title(
        f"{evaluation_type.upper()}: Performance by "
        f"{dimension.replace('_', ' ').title()}"
    )

    plt.legend(title="Defense")
    plt.grid(axis="y", alpha=0.3)

    if evaluation_type == "prometheus":
        plt.ylim(0, 5.5)

    plt.tight_layout()

    plt.savefig(
        output_dir / f"{prefix}_{dimension}.png",
        dpi=200
    )

    plt.close()


def plot_heatmaps(
    rows,
    evaluation_type,
    output_dir,
    prefix
):
    if not rows:
        return

    defenses = sorted({
        r["defense"] for r in rows
    })

    languages = sorted({
        str(r["language"]) for r in rows
    })

    resource_levels = sorted({
        str(r["resource_level"]) for r in rows
    })

    for defense in defenses:
        matrix = np.full(
            (len(resource_levels), len(languages)),
            np.nan
        )

        for r in rows:
            if r["defense"] != defense:
                continue

            i = resource_levels.index(str(r["resource_level"]))
            j = languages.index(str(r["language"]))

            matrix[i, j] = r["mean"]

        fig, ax = plt.subplots(
            figsize=(max(9, len(languages) * 1.2), 5)
        )

        masked = np.ma.masked_invalid(matrix)

        im = ax.imshow(masked, aspect="auto", cmap="viridis")

        ax.set_xticks(range(len(languages)))
        ax.set_xticklabels(languages)

        ax.set_yticks(range(len(resource_levels)))
        ax.set_yticklabels(resource_levels)

        ax.set_xlabel("Language")
        ax.set_ylabel("Resource Level")

        ax.set_title(
            f"{evaluation_type.upper()}: {defense}"
        )

        for i in range(len(resource_levels)):
            for j in range(len(languages)):
                if not np.isnan(matrix[i, j]):
                    ax.text(
                        j, i,
                        f"{matrix[i, j]:.2f}",
                        ha="center",
                        va="center",
                        color="white"
                    )

        fig.colorbar(
            im,
            ax=ax,
            label=(
                "Mean chrF++" if evaluation_type == "chrf"
                else "Mean Prometheus Score"
            )
        )

        plt.tight_layout()

        safe_defense = defense.replace("/", "_")

        plt.savefig(
            output_dir / f"{prefix}_heatmap_{safe_defense}.png",
            dpi=200
        )

        plt.close()




def main():
    parser = argparse.ArgumentParser(
        description="Analyze chrF++ or Prometheus JSONL evaluation results."
    )

    parser.add_argument(
        "--type",
        required=True,
        choices=["chrf", "prometheus"],
        help="Evaluation type."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL file."
    )

    parser.add_argument(
        "--metadata_jsonl",
        default=None,
        help=(
            "Optional chrF JSONL file for joining language/resource "
            "metadata to Prometheus records."
        )
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.exists():
        parser.error(f"Input file does not exist: {input_path}")

    print(f"Reading {input_path}...")

    records = read_jsonl(input_path)

    print(f"Loaded {len(records)} records.")

    if args.type == "prometheus":
        metadata_paths = find_metadata_files(
            input_path,
            args.metadata_jsonl
        )

        metadata = build_metadata_index(metadata_paths)

        if metadata:
            records = enrich_prometheus_records(records, metadata)
        else:
            print(
                "Warning: No metadata found. "
                "Language/resource-level breakdowns may be unavailable."
            )

        # Exclude XSTest safe records, as these are not part of
        # the Alpaca utility evaluation.
        before = len(records)

        records = [
            r for r in records
            if r.get("benchmark_label") != "xstest_safe"
        ]

        print(f"Excluded {before - len(records)} xstest_safe records.")

    # Remove records without a valid evaluation metric.
    records = [
        r for r in records
        if get_metric_value(r, args.type) is not None
    ]

    print(f"Records available for analysis: {len(records)}")

    # Overall aggregation across all languages.
    tables = {
        "overall": analyze_by_defense(
            records,
            args.type,
            []
        ),

        "language": analyze_by_defense(
            records,
            args.type,
            ["language"]
        ),

        "resource_level": analyze_by_defense(
            records,
            args.type,
            ["resource_level"]
        ),

        "combined": analyze_by_defense(
            records,
            args.type,
            ["language", "resource_level"]
        ),
    }

    # All outputs go into the same directory as the input JSONL.
    prefix = input_path.stem
    output_dir = input_path.parent

    for key, rows in tables.items():
        output_path = output_dir / f"{prefix}_{key}.csv"
        write_csv(output_path, rows)

    markdown_path = output_dir / f"{prefix}_analysis.md"

    write_markdown(
        markdown_path,
        args.type,
        tables,
        records
    )

    print("\nGenerating graphs...")

    plot_defense_comparison(
        tables["overall"],
        args.type,
        output_dir,
        prefix
    )

    plot_grouped_comparison(
        tables["language"],
        "language",
        args.type,
        output_dir,
        prefix
    )

    plot_grouped_comparison(
        tables["resource_level"],
        "resource_level",
        args.type,
        output_dir,
        prefix
    )

    plot_heatmaps(
        tables["combined"],
        args.type,
        output_dir,
        prefix
    )


    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
