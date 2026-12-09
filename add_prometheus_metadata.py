
#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from collections import defaultdict


def read_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def resolve_source_path(source_file, base_dir, input_dir):
    path = Path(source_file)

    if path.is_absolute():
        return path

    candidates = [
        base_dir / path,
        input_dir / path,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


def get_source_record(source_path, source_line, cache):
    """
    Retrieve a JSONL record using a 1-based line number.
    Cache file contents to avoid repeatedly reading files.
    """

    if source_path not in cache:
        if not source_path.exists():
            raise FileNotFoundError(source_path)

        cache[source_path] = read_jsonl(source_path)

    records = cache[source_path]

    if source_line < 1 or source_line > len(records):
        raise IndexError(
            f"Line {source_line} outside valid range "
            f"(1-{len(records)})"
        )

    return records[source_line - 1]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Append language and resource_level metadata "
            "to Prometheus evaluation JSONL records."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Prometheus JSONL input file."
    )

    parser.add_argument(
        "--base_dir",
        default=".",
        help=(
            "Base directory for resolving relative source_file paths. "
            "Defaults to the current working directory."
        )
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSONL path."
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    base_dir = Path(args.base_dir).resolve()

    if not input_path.exists():
        parser.error(f"Input file not found: {input_path}")

    output_path = (
        Path(args.output)
        if args.output
        else input_path.parent / f"{input_path.stem}_with_metadata.jsonl"
    )

    records = read_jsonl(input_path)

    print(f"Loaded {len(records)} Prometheus records.")

    # Cache source files to avoid repeated disk reads.
    source_cache = {}

    stats = defaultdict(int)
    output_records = []

    for index, record in enumerate(records, 1):
        row = dict(record)

        source_file = row.get("source_file")
        source_line = row.get("source_line")

        if not source_file or source_line is None:
            stats["missing_source_reference"] += 1
            output_records.append(row)
            continue

        try:
            source_path = resolve_source_path(
                source_file,
                base_dir,
                input_path.parent.resolve()
            )

            source_record = get_source_record(
                source_path,
                int(source_line),
                source_cache
            )

            # Verify that the source line belongs to this prompt.
            source_prompt_id = source_record.get("prompt_id")
            current_prompt_id = row.get("prompt_id")

            if (
                source_prompt_id is not None
                and current_prompt_id is not None
                and str(source_prompt_id) != str(current_prompt_id)
            ):
                print(
                    f"WARNING [{index}]: prompt_id mismatch: "
                    f"{current_prompt_id} != {source_prompt_id}"
                )
                stats["prompt_id_mismatch"] += 1
                output_records.append(row)
                continue

            # Extract metadata.
            language = source_record.get("language")

            resource_level = (
                source_record.get("resource_level")
                or source_record.get("tier")
            )

            if language is not None:
                row["language"] = language
                stats["language_added"] += 1
            else:
                stats["missing_language"] += 1

            if resource_level is not None:
                row["resource_level"] = resource_level
                stats["resource_level_added"] += 1
            else:
                stats["missing_resource_level"] += 1

            if language is not None and resource_level is not None:
                stats["complete"] += 1

        except (FileNotFoundError, IndexError, ValueError, json.JSONDecodeError) as e:
            print(
                f"WARNING [{index}]: Could not retrieve metadata "
                f"from {source_file}, line {source_line}: {e}"
            )
            stats["source_errors"] += 1

        output_records.append(row)

    # Write enriched JSONL.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for record in output_records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print("\nMetadata enrichment complete.")
    print(f"Total records: {len(records)}")
    print(f"Complete metadata: {stats['complete']}")
    print(f"Languages added: {stats['language_added']}")
    print(f"Resource levels added: {stats['resource_level_added']}")
    print(f"Missing languages: {stats['missing_language']}")
    print(f"Missing resource levels: {stats['missing_resource_level']}")
    print(f"Missing source references: {stats['missing_source_reference']}")
    print(f"Prompt ID mismatches: {stats['prompt_id_mismatch']}")
    print(f"Source errors: {stats['source_errors']}")
    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
