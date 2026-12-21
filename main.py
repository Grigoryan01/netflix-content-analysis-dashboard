from __future__ import annotations

import pandas as pd

from src.analysis import build_analysis, business_conclusions, catalogue_insights
from src.data import prepare


def _print_frame(title: str, frame: pd.DataFrame, rows: int = 12) -> None:
    print(f"\n{title}")
    print(frame.head(rows).to_string())


def main() -> None:
    raw, cleaned, profile = prepare()

    print("Phase 1 — Data exploration")
    print(f"Source: {profile['source_path']}")
    print(f"Shape: {profile['shape'][0]:,} rows × {profile['shape'][1]} columns")
    print(f"Columns: {profile['columns']}")
    print("\nDtypes:")
    print(profile["dtypes"].to_string())
    print("\nMissing values:")
    print(profile["missing"].to_string())
    print(f"\nDuplicate rows: {profile['duplicate_rows']}")
    print(f"Duplicate show IDs: {profile['duplicate_show_ids']}")
    print("\nUnique values:")
    print(profile["unique_counts"].to_string())
    print(f"\nRatings outside the standard set: {profile['unusual_ratings'] or 'none'}")
    print(f"Duration values that do not match the content type: {len(profile['mismatched_duration'])}")
    print(
        f"Release years: {profile['release_year_min']}–{profile['release_year_max']}"
    )
    print("\nFirst rows:")
    print(profile["head"].head(3).to_string())
    print("\nLast rows:")
    print(profile["tail"].tail(3).to_string())

    quality = cleaned.attrs["quality"]
    print("\nPhase 2 and 3 — Cleaning and feature engineering")
    print(f"Rows after cleaning: {quality['rows']:,}")
    print("Missing values left in filled fields:")
    print(quality["remaining_missing"].to_string())
    print(f"Dates that could not be parsed: {quality['unparsed_dates']}")
    print(f"Duration unit mismatches: {quality['duration_unit_mismatches']}")
    print(f"Duplicate show IDs: {quality['duplicate_rows']}")
    print(f"Years added: {quality['added_year_range'][0]}–{quality['added_year_range'][1]}")
    preview_columns = [
        "type",
        "title",
        "date_added",
        "added_year",
        "added_month",
        "decade",
        "duration_value",
        "duration_unit",
        "primary_country",
        "primary_genre",
        "content_age",
    ]
    print("\nFeature preview:")
    print(cleaned[preview_columns].head(8).to_string())

    bundle = build_analysis(cleaned)
    print("\nPhase 4 — Catalogue figures")
    print(
        f"Titles {bundle.n_titles:,} · Movies {bundle.n_movies:,} ({bundle.movie_pct:.1f}%) · "
        f"TV shows {bundle.n_shows:,} ({bundle.show_pct:.1f}%)"
    )
    print(f"Release years {bundle.release_min}–{bundle.release_max}")
    _print_frame("Year-over-year additions", bundle.yearly.round(2), rows=20)
    if bundle.duration_stats:
        print("\nMovie runtime (minutes)")
        for key, value in bundle.duration_stats.items():
            print(f"  {key}: {value:.2f}")
        print(f"Movies outside the IQR fences: {len(bundle.outliers):,}")

    print("\nObservations")
    for line in catalogue_insights(bundle):
        print(f"- {line}")

    print("\nBusiness conclusions")
    for item in business_conclusions(bundle):
        print(f"\n{item['section']}")
        print(f"  Discovered: {item['discovered']}")
        print(f"  Meaning: {item['meaning']}")
        print(f"  Implication: {item['implication']}")
        print(f"  Additional data: {item['more_data']}")

    print("\nDashboard: .\\.venv\\Scripts\\python.exe -m streamlit run app.py")


if __name__ == "__main__":
    main()
