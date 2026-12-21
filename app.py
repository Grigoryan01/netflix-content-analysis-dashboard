from __future__ import annotations
from datetime import date
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analysis import AnalysisBundle, build_analysis, business_conclusions, catalogue_insights
from src.data import prepare

RED = "#E50914"
RED_DARK = "#B20710"
INK = "#F5F5F1"
MUTED = "#B3B3B3"
GRID = "#2A2A2A"
MONTH_LABELS = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}


st.set_page_config(
    page_title="Netflix Content Analytics",
    page_icon=":material/movie:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_catalogue() -> pd.DataFrame:
    _raw, cleaned, _profile = prepare()
    return cleaned


def apply_filters(
    df: pd.DataFrame,
    types: list[str],
    year_range: tuple[int, int],
    country: str,
    genre: str,
    rating: str,
) -> pd.DataFrame:
    filtered = df.loc[df["type"].isin(types)].copy()
    filtered = filtered.loc[
        filtered["release_year"].between(year_range[0], year_range[1])
    ]
    if country != "All":
        filtered = filtered.loc[
            filtered["country_list"].map(lambda items: country in items)
        ]
    if genre != "All":
        filtered = filtered.loc[filtered["genre_list"].map(lambda items: genre in items)]
    if rating != "All":
        filtered = filtered.loc[filtered["rating"].eq(rating)]
    return filtered


def apply_chart_style(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": INK, "family": "Arial, sans-serif", "size": 13},
        margin={"l": 12, "r": 12, "t": 48, "b": 12},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"color": MUTED},
        },
        hoverlabel={"bgcolor": "#1B1B1B", "font_size": 13, "font_color": INK},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, color=MUTED, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, color=MUTED, linecolor=GRID)
    return fig


def kpi_card(label: str, value: str) -> str:
    return (
        f'<div class="kpi-card"><div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div></div>'
    )


def bar_chart(
    labels: list[str],
    values: list[float],
    title: str,
    horizontal: bool = False,
    height: int = 420,
    x_title: str = "",
    y_title: str = "",
) -> go.Figure:
    if horizontal:
        fig = go.Figure(
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=RED,
                hovertemplate="%{y}: %{x:,}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed")
    else:
        fig = go.Figure(
            go.Bar(
                x=labels,
                y=values,
                marker_color=RED,
                hovertemplate="%{x}: %{y:,}<extra></extra>",
            )
        )
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title)
    return apply_chart_style(fig, height=height)


def render_overview(bundle: AnalysisBundle) -> None:
    left, right = st.columns((1, 1.3))
    with left:
        fig = go.Figure(
            go.Pie(
                labels=["Movies", "TV Shows"],
                values=[bundle.n_movies, bundle.n_shows],
                hole=0.62,
                marker={"colors": [RED, "#F5F5F1"]},
                textinfo="percent",
                textfont={"color": "#141414", "size": 14},
                hovertemplate="%{label}: %{value:,} titles<extra></extra>",
                sort=False,
            )
        )
        fig.update_layout(title="Movies and TV shows", showlegend=True)
        apply_chart_style(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        decades = bundle.decades
        st.plotly_chart(
            bar_chart(
                decades.index.tolist(),
                decades.to_numpy().tolist(),
                "Titles by release decade",
                y_title="Titles",
                height=380,
            ),
            use_container_width=True,
        )
    st.caption(
        "Each title counts once. A TV show with several seasons is still one title, "
        "so the movie share is a share of titles, not of hours."
    )


def render_trends(bundle: AnalysisBundle) -> None:
    yearly = bundle.yearly
    if yearly.empty:
        st.info("None of the titles in this view have a date added.")
        return

    years = yearly.index.astype(int).tolist()
    fig = go.Figure()
    fig.add_bar(
        x=years,
        y=yearly["titles"],
        name="Titles added",
        marker_color=RED,
        hovertemplate="%{x}: %{y:,.0f} titles<extra></extra>",
    )
    fig.add_scatter(
        x=years,
        y=yearly["moving_avg_3"],
        name="3-year moving average",
        mode="lines+markers",
        line={"color": INK, "width": 2.5},
        hovertemplate="%{x}: %{y:,.1f}<extra></extra>",
    )
    if bundle.partial_year is not None and bundle.partial_year in yearly.index:
        fig.add_vrect(
            x0=bundle.partial_year - 0.5,
            x1=bundle.partial_year + 0.5,
            fillcolor="rgba(229,9,20,0.08)",
            line_width=0,
            annotation_text="Partial year",
            annotation_position="top left",
            annotation_font_color=MUTED,
        )
    fig.update_layout(
        title="Titles added by year",
        xaxis_title="Year added",
        yaxis_title="Titles",
        barmode="overlay",
    )
    apply_chart_style(fig, height=440)
    st.plotly_chart(fig, use_container_width=True)

    growth = yearly.dropna(subset=["growth_pct"])
    left, right = st.columns(2)
    with left:
        colors = [RED_DARK if flag else RED for flag in growth["partial"]]
        fig = go.Figure(
            go.Bar(
                x=growth.index.astype(int).tolist(),
                y=growth["growth_pct"].round(1),
                marker_color=colors,
                hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
            )
        )
        fig.add_hline(y=0, line_color=MUTED, line_width=1)
        fig.update_layout(
            title="Year-over-year growth",
            xaxis_title="Year added",
            yaxis_title="Growth (%)",
        )
        apply_chart_style(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        month_counts = bundle.monthly.reindex(range(1, 13), fill_value=0)
        st.plotly_chart(
            bar_chart(
                [MONTH_LABELS[m] for m in month_counts.index],
                month_counts.to_numpy().tolist(),
                "Titles by month added",
                y_title="Titles",
                height=380,
            ),
            use_container_width=True,
        )
    st.caption(
        "Growth = (current year − previous year) / previous year × 100. "
        "The moving average is a three-year rolling mean of titles added. "
        "A shaded year does not run through December in this file."
    )


def render_geography(bundle: AnalysisBundle) -> None:
    top = bundle.countries.head(12)
    if top.empty:
        st.info("No country is listed for the titles in this view.")
        return
    st.plotly_chart(
        bar_chart(
            top.index.tolist(),
            top.to_numpy().tolist(),
            "Most frequently listed countries",
            horizontal=True,
            height=480,
            x_title="Listings",
        ),
        use_container_width=True,
    )
    st.caption(
        f"{bundle.unknown_country:,} titles in this view have no country. "
        "Co-productions are counted in every listed country, so the bars add up to more than the number of titles."
    )


def render_genre_ratings(bundle: AnalysisBundle) -> None:
    left, right = st.columns(2)
    with left:
        top = bundle.genres.head(12)
        if top.empty:
            st.info("No genre labels in this view.")
        else:
            st.plotly_chart(
                bar_chart(
                    top.index.tolist(),
                    top.to_numpy().tolist(),
                    "Most frequent genre labels",
                    horizontal=True,
                    height=480,
                    x_title="Labels",
                ),
                use_container_width=True,
            )
    with right:
        heat = bundle.rating_by_type_pct
        if heat.empty:
            st.info("No ratings in this view.")
        else:
            fig = go.Figure(
                go.Heatmap(
                    z=heat.to_numpy(),
                    x=heat.columns.tolist(),
                    y=heat.index.tolist(),
                    colorscale=[[0, "#2A2A2A"], [1, RED]],
                    hovertemplate="%{y} · %{x}: %{z:.1f}% of that type<extra></extra>",
                    colorbar={"title": "% of type", "tickfont": {"color": MUTED}},
                )
            )
            fig.update_layout(title="Rating share within each content type")
            apply_chart_style(fig, height=480)
            st.plotly_chart(fig, use_container_width=True)

    known = bundle.ratings.drop(labels=["Unknown"], errors="ignore").head(10)
    if not known.empty:
        st.plotly_chart(
            bar_chart(
                known.index.tolist(),
                known.to_numpy().tolist(),
                "Most common ratings",
                y_title="Titles",
                height=360,
            ),
            use_container_width=True,
        )
    st.caption(
        "Genre bars count labels. A title listed as both Dramas and International Movies appears in both. "
        "The heatmap shows the percentage of movies, and of TV shows, that carry each rating."
    )


def render_duration(bundle: AnalysisBundle) -> None:
    stats = bundle.duration_stats
    minutes = bundle.movie_minutes
    if stats and not minutes.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean runtime", f"{stats['mean']:.0f} min")
        c2.metric("Median runtime", f"{stats['median']:.0f} min")
        c3.metric("Standard deviation", f"{stats['std']:.1f}")
        c4.metric("IQR", f"{stats['iqr']:.0f} min")

        fig = go.Figure(
            go.Histogram(
                x=minutes,
                nbinsx=40,
                marker_color=RED,
                hovertemplate="%{x} min: %{y} movies<extra></extra>",
            )
        )
        for value, name, color in (
            (stats["median"], "Median", INK),
            (stats["q1"], "Q1", MUTED),
            (stats["q3"], "Q3", MUTED),
        ):
            fig.add_vline(
                x=value,
                line_dash="dot",
                line_color=color,
                annotation_text=name,
                annotation_font_color=color,
                annotation_position="top",
            )
        fig.update_layout(title="Movie runtime distribution", xaxis_title="Minutes", yaxis_title="Movies")
        apply_chart_style(fig, height=420)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"Fences for unusual runtimes are {stats['lower_fence']:.0f} and {stats['upper_fence']:.0f} minutes "
            f"(Q1 − 1.5 × IQR and Q3 + 1.5 × IQR). {len(bundle.outliers):,} movies fall outside them."
        )
    else:
        st.info("This view has no movies with a parsed runtime.")

    seasons = bundle.tv_seasons
    if not seasons.empty:
        season_counts = seasons.astype(int).value_counts().sort_index()
        st.plotly_chart(
            bar_chart(
                [str(int(item)) for item in season_counts.index],
                season_counts.to_numpy().tolist(),
                "TV shows by number of seasons",
                y_title="TV shows",
                x_title="Seasons",
                height=360,
            ),
            use_container_width=True,
        )


def render_math(bundle: AnalysisBundle) -> None:
    st.latex(r"Growth = \frac{Current - Previous}{Previous} \times 100")
    st.latex(r"IQR = Q_3 - Q_1")

    yearly = bundle.yearly.dropna(subset=["growth_pct"]).copy()
    if not yearly.empty:
        show = yearly[["titles", "previous", "absolute_change", "np_diff", "growth_pct", "moving_avg_3", "partial"]].copy()
        show = show.rename(
            columns={
                "titles": "Titles",
                "previous": "Previous year",
                "absolute_change": "Change (diff)",
                "np_diff": "Change (np.diff)",
                "growth_pct": "Growth %",
                "moving_avg_3": "3-year average",
                "partial": "Partial year",
            }
        )
        st.dataframe(
            show.style.format(
                {
                    "Titles": "{:,.0f}",
                    "Previous year": "{:,.0f}",
                    "Change (diff)": "{:,.0f}",
                    "Change (np.diff)": "{:,.0f}",
                    "Growth %": "{:.1f}",
                    "3-year average": "{:,.1f}",
                },
                na_rep="—",
            ),
            use_container_width=True,
        )
    else:
        st.info("Not enough dated titles to calculate year-over-year growth.")

    stats = bundle.duration_stats
    if stats:
        left, right = st.columns(2)
        with left:
            st.markdown("**Movie runtime spread**")
            runtime_summary = pd.DataFrame(
                {
                    "Measure": [
                        "Count",
                        "Mean",
                        "Median",
                        "Population std (np.std)",
                        "Population variance (np.var)",
                        "10th percentile",
                        "Q1",
                        "Q3",
                        "90th percentile",
                        "IQR",
                        "Lower fence",
                        "Upper fence",
                    ],
                    "Minutes": [
                        stats["count"],
                        stats["mean"],
                        stats["median"],
                        stats["std"],
                        stats["var"],
                        stats["p10"],
                        stats["q1"],
                        stats["q3"],
                        stats["p90"],
                        stats["iqr"],
                        stats["lower_fence"],
                        stats["upper_fence"],
                    ],
                }
            )
            st.dataframe(
                runtime_summary.style.format({"Minutes": "{:,.2f}"}),
                use_container_width=True,
                hide_index=True,
            )
        with right:
            short = int((bundle.outliers["outlier_side"] == "short").sum()) if not bundle.outliers.empty else 0
            long = int((bundle.outliers["outlier_side"] == "long").sum()) if not bundle.outliers.empty else 0
            st.markdown("**Unusual movie runtimes**")
            st.write(f"{short:,} shorter than the lower fence, and {long:,} longer than the upper fence.")
            if not bundle.outliers.empty:
                # Clear DataFrame attrs before sorting/concatenating. Some pandas
                # versions compare attrs containing Series as booleans, which is
                # ambiguous and can break nsmallest/nlargest/concat.
                outliers = bundle.outliers.copy()
                outliers.attrs = {}
                outliers = outliers.reset_index(drop=True)

                shortest_outliers = outliers.sort_values(
                    "duration_value", ascending=True, kind="stable"
                ).head(5).copy()
                longest_outliers = outliers.sort_values(
                    "duration_value", ascending=False, kind="stable"
                ).head(5).copy()
                shortest_outliers.attrs = {}
                longest_outliers.attrs = {}

                preview = pd.concat(
                    [shortest_outliers, longest_outliers],
                    ignore_index=True,
                ).drop_duplicates(subset=["title"])
                preview.attrs = {}
                st.dataframe(
                    preview.rename(
                        columns={
                            "title": "Title",
                            "release_year": "Released",
                            "primary_country": "Country",
                            "primary_genre": "Genre",
                            "duration_value": "Minutes",
                            "rating": "Rating",
                            "outlier_side": "Side",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    st.markdown("**Percentage distribution**")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.caption("Content type")
        st.dataframe(
            bundle.type_share.rename(columns={"type": "Type", "count": "Titles", "percentage": "Share %"}).style.format({"Share %": "{:.1f}"}),
            use_container_width=True,
            hide_index=True,
        )
    with c2:
        st.caption("Top genre labels")
        genre_view = bundle.genre_share.head(8).rename(
            columns={"genre": "Genre", "count": "Labels", "percentage": "Share %"}
        )
        st.dataframe(
            genre_view.style.format({"Share %": "{:.1f}"}),
            use_container_width=True,
            hide_index=True,
        )
    with c3:
        st.caption("Ratings")
        rating_view = bundle.rating_share.head(8).rename(
            columns={"rating": "Rating", "count": "Titles", "percentage": "Share %"}
        )
        st.dataframe(
            rating_view.style.format({"Share %": "{:.1f}"}),
            use_container_width=True,
            hide_index=True,
        )
    st.caption(
        "Genre share is the share of genre labels, not the share of titles. "
        "np.std and np.var use the population divisor (N). pandas uses N − 1 by default; this page follows NumPy."
    )


def render_conclusions(bundle: AnalysisBundle) -> None:
    for item in business_conclusions(bundle):
        with st.expander(item["section"], expanded=False):
            st.markdown(f"**What this shows.** {item['discovered']}")
            st.markdown(f"**What it means.** {item['meaning']}")
            st.markdown(f"**What a catalogue team might do with it.** {item['implication']}")
            st.markdown(f"**What else would help.** {item['more_data']}")


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #141414; }
        [data-testid="stSidebar"] { background-color: #181818; border-right: 1px solid #2A2A2A; }
        [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] label {
            color: #F5F5F1;
        }
        .hero {
            border-bottom: 1px solid #2A2A2A;
            padding-bottom: 12px;
            margin-bottom: 8px;
        }
        .hero-kicker {
            color: #E50914;
            letter-spacing: 0.16em;
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            margin-bottom: 4px;
        }
        .hero h1 {
            font-size: 2.1rem;
            line-height: 1.15;
            margin: 0 0 6px 0;
            color: #F5F5F1;
        }
        .hero p { color: #B3B3B3; margin: 0; font-size: 1.02rem; }
        .meta { color: #8C8C8C; font-size: 0.88rem; margin-top: 8px; }
        .kpi-card {
            background: #1B1B1B;
            border: 1px solid #2A2A2A;
            border-top: 3px solid #E50914;
            border-radius: 10px;
            padding: 16px 18px 14px 18px;
            min-height: 108px;
        }
        .kpi-value { color: #F5F5F1; font-size: 1.85rem; font-weight: 700; line-height: 1.1; }
        .kpi-label {
            color: #B3B3B3;
            margin-top: 8px;
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .insight {
            background: #1B1B1B;
            border-left: 3px solid #E50914;
            border-radius: 6px;
            padding: 12px 14px;
            margin-bottom: 8px;
            color: #F5F5F1;
        }
        h2, h3 { color: #F5F5F1; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_css()
    catalogue = load_catalogue()
    full = build_analysis(catalogue)

    st.sidebar.markdown("### Filters")
    st.sidebar.caption("Filters apply to every chart, insight, and conclusion below.")
    types = st.sidebar.multiselect(
        "Content type",
        options=["Movie", "TV Show"],
        default=["Movie", "TV Show"],
    )
    year_min = int(catalogue["release_year"].min())
    year_max = int(catalogue["release_year"].max())
    year_range = st.sidebar.slider(
        "Release year",
        min_value=year_min,
        max_value=year_max,
        value=(year_min, year_max),
    )
    countries = ["All"] + sorted(catalogue["country_list"].explode().dropna().unique().tolist())
    genres = ["All"] + sorted(catalogue["genre_list"].explode().dropna().unique().tolist())
    ratings = ["All"] + sorted(catalogue["rating"].dropna().unique().tolist())
    country = st.sidebar.selectbox("Country", countries, index=0)
    genre = st.sidebar.selectbox("Genre", genres, index=0)
    rating = st.sidebar.selectbox("Rating", ratings, index=0)

    if not types:
        types = ["Movie", "TV Show"]
        st.sidebar.warning("Select at least one content type. Showing both.")

    filtered = apply_filters(catalogue, types, year_range, country, genre, rating)
    bundle = build_analysis(filtered)

    through = "not recorded"
    if full.catalogue_through is not None:
        through = full.catalogue_through.strftime("%d %B %Y")

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">Catalogue study</div>
            <h1>Netflix Content Analytics</h1>
            <p>Exploring global content distribution and catalogue trends.</p>
            <div class="meta">
                {full.n_titles:,} titles · 12 source columns · additions recorded through {through}
                · analysis date {date.today().strftime("%d %B %Y")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if len(filtered) != len(catalogue):
        st.caption(f"Showing {len(filtered):,} of {len(catalogue):,} titles for the current filters.")

    year_span = f"{bundle.release_min}–{bundle.release_max}" if bundle.n_titles else "—"
    cards = st.columns(4)
    values = [
        ("Total titles", f"{bundle.n_titles:,}"),
        ("Movies", f"{bundle.n_movies:,}"),
        ("TV shows", f"{bundle.n_shows:,}"),
        ("Release year range", year_span),
    ]
    for column, (label, value) in zip(cards, values):
        column.markdown(kpi_card(label, value), unsafe_allow_html=True)

    st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

    if bundle.n_titles == 0:
        st.warning("No titles match these filters. Widen the year range or reset a dropdown to All.")
        return

    st.header("1. Content overview")
    render_overview(bundle)

    st.header("2. Content trends")
    render_trends(bundle)

    st.header("3. Geographic insights")
    render_geography(bundle)

    st.header("4. Genre and ratings")
    render_genre_ratings(bundle)

    st.header("5. Duration")
    render_duration(bundle)

    st.header("Catalogue observations")
    st.caption("These sentences describe the file in the current view. They are not claims about what viewers prefer.")
    for line in catalogue_insights(bundle):
        st.markdown(f'<div class="insight">{line}</div>', unsafe_allow_html=True)

    st.header("6. Mathematical analysis")
    render_math(bundle)

    st.header("7. Business conclusions")
    st.caption("Each note follows the charts above and uses the same filtered titles.")
    render_conclusions(bundle)


if __name__ == "__main__":
    main()
