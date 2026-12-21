"""Load, explore, clean, and engineer features for the Netflix titles catalogue."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_CANDIDATES = (
    PROJECT_ROOT / "data" / "netflix_titles.csv",
    Path(r"C:\Users\Lenovo\Desktop\netflix-analytics\data\netflix_titles.csv"),
)

TEXT_COLUMNS = (
    "show_id",
    "type",
    "title",
    "director",
    "cast",
    "country",
    "date_added",
    "rating",
    "duration",
    "listed_in",
    "description",
)

STANDARD_RATINGS = {
    "G",
    "PG",
    "PG-13",
    "R",
    "NC-17",
    "NR",
    "UR",
    "TV-Y",
    "TV-Y7",
    "TV-Y7-FV",
    "TV-G",
    "TV-PG",
    "TV-14",
    "TV-MA",
}

DURATION_PATTERN = re.compile(r"(\d+)")


def resolve_data_path(path: str | Path | None = None) -> Path:
    if path is not None:
        candidate = Path(path)
        if not candidate.exists():
            raise FileNotFoundError(f"CSV not found: {candidate}")
        return candidate
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    searched = "\n".join(str(item) for item in DATA_CANDIDATES)
    raise FileNotFoundError(f"netflix_titles.csv was not found. Looked in:\n{searched}")


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Phase 1, steps 1–2: read the catalogue CSV."""
    source = resolve_data_path(path)
    frame = pd.read_csv(source)
    frame.columns = (
        frame.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    )
    frame.attrs["source_path"] = str(source)
    return frame


def _split_list(value: object) -> list[str]:
    if value is None or value is pd.NA:
        return []
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text == "" or text.lower() in {"unknown", "<na>", "nan"}:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def _first_label(items: object) -> str:
    """First entry of a country or genre list. Empty stays Unknown."""
    if items is None or items is pd.NA:
        return "Unknown"
    try:
        if len(items) == 0:  # type: ignore[arg-type]
            return "Unknown"
        return str(items[0])  # type: ignore[index]
    except TypeError:
        return "Unknown"


def explore(df: pd.DataFrame) -> dict[str, object]:
    """Phase 1, steps 3–10: profile every column before cleaning."""
    missing = pd.DataFrame(
        {
            "missing": df.isnull().sum(),
            "missing_pct": (df.isnull().mean() * 100).round(2),
        }
    ).sort_values("missing", ascending=False)

    unique_counts = df.nunique(dropna=False).rename("unique_values")
    categorical = df.select_dtypes(include=["object", "string"]).columns
    top_values = {
        column: df[column].value_counts(dropna=False).head(8)
        for column in categorical
        if column not in {"title", "description", "cast", "director"}
    }

    ratings = set(df["rating"].dropna().unique()) if "rating" in df.columns else set()
    unusual_ratings = sorted(ratings - STANDARD_RATINGS)

    duration = df["duration"].fillna("").astype(str) if "duration" in df.columns else pd.Series(dtype=str)
    movie_mask = df["type"].eq("Movie") if "type" in df.columns else pd.Series(False, index=df.index)
    mismatched_duration = df.loc[
        (movie_mask & ~duration.str.contains("min", case=False))
        | (~movie_mask & duration.ne("") & ~duration.str.contains("Season", case=False))
    ]

    blank_text = {}
    for column in TEXT_COLUMNS:
        if column not in df.columns:
            continue
        stripped = df[column].fillna("").astype(str).str.strip()
        blank_text[column] = int((stripped == "").sum())

    return {
        "source_path": df.attrs.get("source_path", ""),
        "head": df.head(),
        "tail": df.tail(),
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str),
        "describe": df.describe(include="all"),
        "missing": missing,
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_show_ids": int(df["show_id"].duplicated().sum()) if "show_id" in df.columns else 0,
        "unique_counts": unique_counts,
        "top_values": top_values,
        "unusual_ratings": unusual_ratings,
        "mismatched_duration": mismatched_duration,
        "blank_text": blank_text,
        "release_year_min": int(df["release_year"].min()) if "release_year" in df.columns else None,
        "release_year_max": int(df["release_year"].max()) if "release_year" in df.columns else None,
    }


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Phases 2 and 3: fill gaps, parse dates and durations, and add analysis columns."""
    clean = df.copy()

    for column in TEXT_COLUMNS:
        if column in clean.columns:
            clean[column] = clean[column].astype("string").str.strip()
            clean[column] = clean[column].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    # Phase 2, steps 1–4. These fields are missing because the source file
    # never recorded them. "Unknown" keeps the row without inventing a person,
    # country, or rating.
    for column in ("director", "cast", "country", "rating"):
        clean[column] = clean[column].fillna("Unknown")

    # Phase 2, step 5. Ten rows have no date_added; those stay missing.
    clean["date_added"] = pd.to_datetime(
        clean["date_added"],
        format="%B %d, %Y",
        errors="coerce",
    )

    # Phase 2, step 6 and Phase 3: addition timing.
    clean["added_year"] = clean["date_added"].dt.year.astype("Int64")
    clean["added_month"] = clean["date_added"].dt.month.astype("Int64")
    clean["added_month_name"] = clean["date_added"].dt.month_name()
    clean["added_quarter"] = clean["date_added"].dt.quarter.astype("Int64")

    # Phase 2, steps 7–8 and Phase 3 duration columns.
    extracted = clean["duration"].map(_parse_duration)
    clean["duration_value"] = extracted.map(lambda item: item[0]).astype("Float64")
    clean["duration_unit"] = extracted.map(lambda item: item[1])
    clean["movie_minutes"] = clean["duration_value"].where(clean["type"].eq("Movie"))
    clean["tv_seasons"] = clean["duration_value"].where(clean["type"].eq("TV Show"))

    # Phase 2, steps 9–10 and Phase 3 primary labels.
    # Keep real Python lists. Pandas 3 would otherwise store them as arrays,
    # and `if items` then fails while filtering.
    clean["country_list"] = pd.Series(
        [_split_list(value) for value in clean["country"].tolist()],
        index=clean.index,
        dtype=object,
    )
    clean["genre_list"] = pd.Series(
        [_split_list(value) for value in clean["listed_in"].tolist()],
        index=clean.index,
        dtype=object,
    )
    clean["primary_country"] = clean["country_list"].map(_first_label)
    clean["primary_genre"] = clean["genre_list"].map(_first_label)

    decade_start = (clean["release_year"] // 10) * 10
    clean["decade"] = decade_start.astype(int).astype(str) + "s"

    # Difference between the year a title was added and the year it was released.
    # Missing date_added leaves content_age empty rather than zero.
    clean["content_age"] = clean["added_year"].astype("Float64") - clean["release_year"]

    clean.attrs["source_path"] = df.attrs.get("source_path", "")
    clean.attrs["quality"] = validate_clean(clean)
    return clean


def _parse_duration(value: object) -> tuple[float, str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return (np.nan, "unknown")
    text = str(value).strip()
    if text == "" or text.lower() in {"unknown", "<na>", "nan"}:
        return (np.nan, "unknown")
    match = DURATION_PATTERN.search(text)
    number = float(match.group(1)) if match else np.nan
    lowered = text.lower()
    if "min" in lowered:
        return (number, "min")
    if "season" in lowered:
        return (number, "seasons")
    return (number, "unknown")


def validate_clean(df: pd.DataFrame) -> dict[str, object]:
    """Phase 2, step 11: confirm the cleaned frame is ready for analysis."""
    remaining_missing = df[
        ["director", "cast", "country", "rating", "duration_value", "primary_genre"]
    ].isnull().sum()
    unparsed_dates = int(df["date_added"].isna().sum())
    bad_units = df.loc[
        (df["type"].eq("Movie") & df["duration_unit"].ne("min"))
        | (df["type"].eq("TV Show") & df["duration_unit"].ne("seasons"))
    ]
    return {
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
        "remaining_missing": remaining_missing,
        "unparsed_dates": unparsed_dates,
        "duration_unit_mismatches": int(len(bad_units)),
        "duplicate_rows": int(df.duplicated(subset=["show_id"]).sum()),
        "added_year_range": (
            int(df["added_year"].min()) if df["added_year"].notna().any() else None,
            int(df["added_year"].max()) if df["added_year"].notna().any() else None,
        ),
    }


def prepare(path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run exploration on the raw file, then return the cleaned catalogue."""
    raw = load_raw(path)
    profile = explore(raw)
    cleaned = clean_and_engineer(raw)
    return raw, cleaned, profile
