"""Console summary formatting for build_manifest runs."""

from __future__ import annotations

from collections import Counter

import pandas as pd


def print_summary(
    total_found: int,
    already_existing: int,
    added: int,
    rejected_counts: Counter[str],
    final_df: pd.DataFrame,
    missing_paths: list[str] | None,
    dry_run: bool,
    dataset_name: str | None = None,
    domain: str | None = None,
) -> None:
    """Print an execution summary to stdout."""
    header = (
        f"=== build_manifest summary [{dataset_name}] ==="
        if dataset_name
        else "=== build_manifest summary ==="
    )
    print(header)
    if domain:
        print(f"Domain:              {domain}")
    if dry_run:
        print("Mode: DRY RUN (no files written)")
    print(f"Files found:         {total_found}")
    print(f"Already existing:    {already_existing}")
    print(f"Added:               {added}")

    total_rejected = sum(rejected_counts.values())
    print(f"Rejected:            {total_rejected}")
    for reason, count in sorted(rejected_counts.items()):
        print(f"  - {reason}: {count}")
    print(f"Total manifest rows: {len(final_df)}")

    if not final_df.empty:
        if "domain" in final_df.columns:
            print("\nCounts by domain:")
            for dom, count in (
                final_df["domain"].value_counts().sort_index().items()
            ):
                print(f"  - {dom or '<none>'}: {count}")

        print("\nCounts by char_type:")
        for char_type, count in (
            final_df["char_type"].value_counts().sort_index().items()
        ):
            print(f"  - {char_type}: {count}")

        print("\nCounts by lighting / brightness:")
        lb_counts = (
            final_df.groupby(["lighting", "brightness"], sort=True)
            .size()
            .items()
        )
        for (lighting, brightness), count in lb_counts:
            l_label = lighting if lighting else "<none>"
            b_label = brightness if brightness else "<none>"
            print(f"  - {l_label} / {b_label}: {count}")

    if missing_paths is not None:
        print(f"\nMissing files referenced in manifest: {len(missing_paths)}")
        for missing_path in missing_paths:
            print(f"  - {missing_path}")
