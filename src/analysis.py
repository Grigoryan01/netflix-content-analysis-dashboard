"""Catalogue analysis, mathematical checks, insights, and business write-ups."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AnalysisBundle:
    """Numbers the dashboard and the written conclusions both read."""

    n_titles: int
    n_movies: int
    n_shows: int
    movie_pct: float
    show_pct: float
    release_min: int
    release_max: int
    catalogue_through: pd.Timestamp | None
    missing_added_dates: int
    partial_year: int | None
    yearly: pd.DataFrame
    monthly: pd.Series
    countries: pd.Series
    unknown_country: int
    genres: pd.Series
    primary_genres: pd.Series
    ratings: pd.Series
    rating_by_type: pd.DataFrame
    rating_by_type_pct: pd.DataFrame
    decades: pd.Series
    movie_minutes: pd.Series
    tv_seasons: pd.Series
    duration_stats: dict[str, float]
    outliers: pd.DataFrame
    type_share: pd.DataFrame
    genre_share: pd.DataFrame
    rating_share: pd.DataFrame


def _complete_years(yearly: pd.DataFrame) -> pd.DataFrame:
    if "partial" not in yearly.columns:
        return yearly
    return yearly.loc[~yearly["partial"]].copy()


def content_mix(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["type"].value_counts()
    share = df["type"].value_counts(normalize=True) * 100
    table = pd.DataFrame({"titles": counts, "percentage": share.round(2)})
    table.index.name = "type"
    return table


def yearly_additions(df: pd.DataFrame, partial_year: int | None) -> pd.DataFrame:
    """Titles added each year, year-over-year change, and a 3-year moving average."""
    counts = (
        df.dropna(subset=["added_year"])
        .groupby("added_year")
        .size()
        .astype(float)
        .sort_index()
    )
    counts.index = counts.index.astype(int)
    if not counts.empty:
        # Keep empty years in the span so a gap is not treated as the previous year.
        full_index = range(int(counts.index.min()), int(counts.index.max()) + 1)
        counts = counts.reindex(full_index, fill_value=0.0)
    previous = counts.shift(1)
    previous = previous.mask(previous.eq(0))
    # pandas diff is the absolute change. np.diff is the same series, aligned
    # to every year after the first.
    absolute_np = pd.Series(np.diff(counts.to_numpy()), index=counts.index[1:], dtype=float)
    table = pd.DataFrame(
        {
            "titles": counts,
            "previous": previous,
            "absolute_change": counts.diff(),
            "np_diff": absolute_np,
            "growth_pct": ((counts - previous) / previous) * 100,
            "moving_avg_3": counts.rolling(3).mean(),
        }
    )
    table["partial"] = False
    if partial_year is not None and partial_year in table.index:
        table.loc[partial_year, "partial"] = True
    table.index.name = "added_year"
    return table


def detect_partial_year(df: pd.DataFrame) -> int | None:
    """The latest addition year is partial when the file does not reach December."""
    dated = df.dropna(subset=["date_added"])
    if dated.empty:
        return None
    latest = dated["date_added"].max()
    if latest.month < 12:
        return int(latest.year)
    return None


def country_distribution(df: pd.DataFrame) -> tuple[pd.Series, int]:
    """Count every listed country. One title can contribute to several countries."""
    lists = df["country_list"]
    unknown = int(lists.map(len).eq(0).sum())
    exploded = lists.explode().dropna()
    exploded = exploded[exploded.ne("Unknown")]
    counts = exploded.value_counts()
    counts.index.name = "country"
    return counts, unknown


def genre_distribution(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    exploded = df["genre_list"].explode().dropna()
    exploded = exploded[exploded.ne("Unknown")]
    all_genres = exploded.value_counts()
    all_genres.index.name = "genre"
    primary = df.loc[df["primary_genre"].ne("Unknown"), "primary_genre"].value_counts()
    primary.index.name = "primary_genre"
    return all_genres, primary


def rating_tables(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    ratings = df["rating"].value_counts()
    ratings.index.name = "rating"
    crosstab = pd.crosstab(df["rating"], df["type"])
    within_type = pd.crosstab(df["rating"], df["type"], normalize="columns") * 100
    return ratings, crosstab, within_type.round(2)


def movie_duration_stats(minutes: pd.Series) -> dict[str, float]:
    values = minutes.dropna().to_numpy(dtype=float)
    if values.size == 0:
        return {}
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return {
        "count": float(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "var": float(np.var(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "p10": float(np.percentile(values, 10)),
        "q1": float(q1),
        "q3": float(q3),
        "p90": float(np.percentile(values, 90)),
        "iqr": float(iqr),
        "lower_fence": float(q1 - 1.5 * iqr),
        "upper_fence": float(q3 + 1.5 * iqr),
    }


def duration_outliers(df: pd.DataFrame, stats: dict[str, float]) -> pd.DataFrame:
    if not stats:
        return pd.DataFrame()
    movies = df.loc[df["type"].eq("Movie") & df["duration_value"].notna()].copy()
    low = stats["lower_fence"]
    high = stats["upper_fence"]
    flagged = movies.loc[
        (movies["duration_value"] < low) | (movies["duration_value"] > high),
        ["title", "release_year", "primary_country", "primary_genre", "duration_value", "rating"],
    ].copy()
    flagged["outlier_side"] = np.where(
        flagged["duration_value"] < low, "short", "long"
    )
    return flagged.sort_values("duration_value")


def percentage_table(counts: pd.Series, label: str) -> pd.DataFrame:
    total = float(counts.sum())
    if total == 0:
        return pd.DataFrame(columns=[label, "count", "percentage"])
    table = counts.rename("count").reset_index()
    table["percentage"] = (table["count"] / total) * 100
    return table


def build_analysis(df: pd.DataFrame) -> AnalysisBundle:
    mix = content_mix(df)
    n_movies = int(mix["titles"].get("Movie", 0))
    n_shows = int(mix["titles"].get("TV Show", 0))
    n_titles = int(len(df))
    partial_year = detect_partial_year(df)
    yearly = yearly_additions(df, partial_year)
    monthly = (
        df.dropna(subset=["added_month"])
        .groupby("added_month")
        .size()
        .sort_index()
    )
    countries, unknown_country = country_distribution(df)
    genres, primary_genres = genre_distribution(df)
    ratings, rating_by_type, rating_by_type_pct = rating_tables(df)
    decades = df["decade"].value_counts().sort_index()
    minutes = df.loc[df["type"].eq("Movie"), "duration_value"].dropna()
    seasons = df.loc[df["type"].eq("TV Show"), "duration_value"].dropna()
    stats = movie_duration_stats(minutes)
    dated = df.dropna(subset=["date_added"])
    catalogue_through = dated["date_added"].max() if not dated.empty else None

    return AnalysisBundle(
        n_titles=n_titles,
        n_movies=n_movies,
        n_shows=n_shows,
        movie_pct=float(mix["percentage"].get("Movie", 0.0)),
        show_pct=float(mix["percentage"].get("TV Show", 0.0)),
        release_min=int(df["release_year"].min()) if n_titles else 0,
        release_max=int(df["release_year"].max()) if n_titles else 0,
        catalogue_through=catalogue_through,
        missing_added_dates=int(df["date_added"].isna().sum()),
        partial_year=partial_year,
        yearly=yearly,
        monthly=monthly,
        countries=countries,
        unknown_country=unknown_country,
        genres=genres,
        primary_genres=primary_genres,
        ratings=ratings,
        rating_by_type=rating_by_type,
        rating_by_type_pct=rating_by_type_pct,
        decades=decades,
        movie_minutes=minutes,
        tv_seasons=seasons,
        duration_stats=stats,
        outliers=duration_outliers(df, stats),
        type_share=percentage_table(mix["titles"], "type"),
        genre_share=percentage_table(genres, "genre"),
        rating_share=percentage_table(ratings, "rating"),
    )


def _fmt_int(value: float | int) -> str:
    return f"{value:,.0f}"


def _fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def catalogue_insights(bundle: AnalysisBundle) -> list[str]:
    """Short catalogue observations. These describe the file, not viewer taste."""
    if bundle.n_titles == 0:
        return ["The current filters match no titles."]

    lines = [
        (
            f"Movies represent approximately {_fmt_pct(bundle.movie_pct)} of this view "
            f"({_fmt_int(bundle.n_movies)} movies and {_fmt_int(bundle.n_shows)} TV shows)."
        )
    ]

    if not bundle.countries.empty:
        top_country = bundle.countries.index[0]
        top_count = int(bundle.countries.iloc[0])
        lines.append(
            f"{top_country} is the most frequently listed country "
            f"({_fmt_int(top_count)} listings). A title with several countries is counted once for each."
        )
    if bundle.unknown_country:
        lines.append(
            f"{_fmt_int(bundle.unknown_country)} titles have no production country in the source file."
        )

    known_ratings = bundle.ratings.drop(labels=["Unknown"], errors="ignore")
    if not known_ratings.empty:
        lines.append(
            f"{known_ratings.index[0]} is the most common rating "
            f"({_fmt_int(int(known_ratings.iloc[0]))} titles)."
        )

    if len(bundle.genres) >= 2:
        first, second = bundle.genres.index[0], bundle.genres.index[1]
        lines.append(
            f"The most frequent genre labels are {first} and {second}. "
            "Labels such as International Movies describe the catalogue category, and one title can carry several labels."
        )

    complete = _complete_years(bundle.yearly)
    if not complete.empty:
        peak_year = int(complete["titles"].idxmax())
        peak_count = int(complete.loc[peak_year, "titles"])
        lines.append(
            f"Among complete addition years, {peak_year} has the most new titles ({_fmt_int(peak_count)})."
        )
    if bundle.partial_year is not None:
        partial_count = int(bundle.yearly.loc[bundle.partial_year, "titles"])
        through = ""
        if bundle.catalogue_through is not None:
            through = bundle.catalogue_through.strftime("%d %B %Y")
        lines.append(
            f"{bundle.partial_year} is a partial year in this file"
            + (f" (additions recorded through {through})" if through else "")
            + f", with {_fmt_int(partial_count)} titles. It should not be read as a full-year decline."
        )

    stats = bundle.duration_stats
    if stats:
        lines.append(
            f"Movie runtime averages {stats['mean']:.0f} minutes, with a median of {stats['median']:.0f}. "
            f"The interquartile range is {stats['iqr']:.0f} minutes, and "
            f"{_fmt_int(len(bundle.outliers))} movies fall outside the 1.5 IQR fences."
        )
    if bundle.missing_added_dates:
        lines.append(
            f"{_fmt_int(bundle.missing_added_dates)} titles have no date_added, so they stay in the catalogue counts and drop out of addition-year trends."
        )
    return lines


def business_conclusions(bundle: AnalysisBundle) -> list[dict[str, str]]:
    """Four-part write-up for each major view. Figures follow the current filter."""
    if bundle.n_titles == 0:
        return []

    stats = bundle.duration_stats
    complete = _complete_years(bundle.yearly)
    top_country = bundle.countries.index[0] if not bundle.countries.empty else "Unknown"
    top_country_n = int(bundle.countries.iloc[0]) if not bundle.countries.empty else 0
    country_listings = int(bundle.countries.sum()) if not bundle.countries.empty else 0
    top_genres = list(bundle.genres.head(3).index)
    genre_text = ", ".join(top_genres) if top_genres else "no genre labels"
    top_rating = "Unknown"
    known_ratings = bundle.ratings.drop(labels=["Unknown"], errors="ignore")
    if not known_ratings.empty:
        top_rating = str(known_ratings.index[0])
        rating_n = int(known_ratings.iloc[0])
        rating_pct = 100 * rating_n / bundle.n_titles
    else:
        rating_n = 0
        rating_pct = 0.0

    if len(complete) >= 2:
        last_year = int(complete.index[-1])
        prev_year = int(complete.index[-2])
        last_growth = complete.loc[last_year, "growth_pct"]
        last_titles = int(complete.loc[last_year, "titles"])
        prev_titles = int(complete.loc[prev_year, "titles"])
        direction = "higher" if last_growth >= 0 else "lower"
        trend_discovery = (
            f"Additions rise sharply after 2015. In the last two complete years, "
            f"{last_year} has {_fmt_int(last_titles)} titles compared with {_fmt_int(prev_titles)} in {prev_year}, "
            f"which is {abs(last_growth):.1f}% {direction}."
        )
    elif len(complete) == 1:
        only_year = int(complete.index[0])
        trend_discovery = (
            f"This view has one complete addition year, {only_year}, "
            f"with {_fmt_int(int(complete.loc[only_year, 'titles']))} titles."
        )
    else:
        trend_discovery = "This view has no complete addition year to compare."

    if stats:
        duration_discovery = (
            f"Movie runtimes have a mean of {stats['mean']:.0f} minutes and a median of {stats['median']:.0f}. "
            f"The population standard deviation is {stats['std']:.1f} minutes (variance {stats['var']:.0f}). "
            f"Q1 is {stats['q1']:.0f} and Q3 is {stats['q3']:.0f}, so the IQR is {stats['iqr']:.0f}. "
            f"{_fmt_int(len(bundle.outliers))} movies sit outside {stats['lower_fence']:.0f}–{stats['upper_fence']:.0f} minutes."
        )
    else:
        duration_discovery = "This view contains no movies with a parsed runtime."

    return [
        {
            "section": "Content overview",
            "discovered": (
                f"The current view has {_fmt_int(bundle.n_titles)} titles: "
                f"{_fmt_int(bundle.n_movies)} movies ({_fmt_pct(bundle.movie_pct)}) and "
                f"{_fmt_int(bundle.n_shows)} TV shows ({_fmt_pct(bundle.show_pct)}). "
                f"Release years run from {bundle.release_min} to {bundle.release_max}."
            ),
            "meaning": (
                "The file is a count of titles, and movies are the larger share. "
                "A TV show still counts as one title whether it has one season or several."
            ),
            "implication": (
                "Catalogue planning should separate movies and series. A target such as "
                "'add more titles' will look very different if those titles are films or multi-season shows."
            ),
            "more_data": (
                "Hours watched, completion, and the cost of each title would show whether the larger movie count "
                "matches how the catalogue is actually used."
            ),
        },
        {
            "section": "Content trends",
            "discovered": trend_discovery
            + (
                f" {bundle.partial_year} stops before December, so its lower count is an incomplete year."
                if bundle.partial_year is not None
                else ""
            ),
            "meaning": (
                "The three-year moving average smooths single-year jumps. "
                "Growth here is the change in titles added, using (current − previous) / previous × 100. "
                "It is not a change in subscribers or viewing."
            ),
            "implication": (
                "A drop in the newest partial year is not evidence that acquisition slowed. "
                "Compare complete years, and treat the moving average as the trend line when a single year spikes."
            ),
            "more_data": (
                "The date a title left the catalogue, plus region-level launch dates, would separate "
                "a growing library from a library that is only being restocked in some markets."
            ),
        },
        {
            "section": "Geographic insights",
            "discovered": (
                f"{top_country} leads with {_fmt_int(top_country_n)} country listings "
                f"out of {_fmt_int(country_listings)}. "
                f"{_fmt_int(bundle.unknown_country)} titles have no country."
            ),
            "meaning": (
                "Country counts are listings, not exclusive origin. "
                "A co-production is counted in every country named on the row, so the bars sum to more than the number of titles."
            ),
            "implication": (
                f"A slate review that starts from {top_country} will describe the largest listing, "
                "and it will miss how much of the catalogue is co-produced or unlabelled."
            ),
            "more_data": (
                "A single primary production country, the language track, and availability by market "
                "would show where a title was made and where it can be watched."
            ),
        },
        {
            "section": "Genre and ratings",
            "discovered": (
                f"The most common genre labels are {genre_text}. "
                f"{top_rating} is the most common rating, on {_fmt_int(rating_n)} titles "
                f"({_fmt_pct(rating_pct)} of this view)."
            ),
            "meaning": (
                "Genre percentages are shares of labels, and many titles carry more than one. "
                "International Movies and International TV Shows are catalogue buckets that overlap with story genres such as Dramas. "
                "A rating is an age classification on the title, not a measure of demand."
            ),
            "implication": (
                "Programming comparisons should use the story genres and the age rating separately. "
                "Combining them into one ranking mixes two different labelling systems."
            ),
            "more_data": (
                "Viewer age mix, parental-control usage, and search-to-play rates by genre "
                "would show which labels correspond to demand."
            ),
        },
        {
            "section": "Duration",
            "discovered": duration_discovery,
            "meaning": (
                "The median is the better typical runtime because a handful of very long films pull the mean up. "
                "np.std here is the population standard deviation, dividing by the number of movies. "
                "The IQR fences flag unusual runtimes; they do not mark data errors by themselves. "
                "Short outliers are often specials, and long outliers are often epics or director's cuts."
            ),
            "implication": (
                "A 'standard film' assumption near the median will mis-classify specials and long features. "
                "Runtime filters and recommendation bands should keep that spread."
            ),
            "more_data": (
                "Episode counts, average episode length, and whether a short title is a special "
                "would make TV duration comparable to movie minutes."
            ),
        },
    ]
