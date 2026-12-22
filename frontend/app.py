import os

import httpx
import pandas as pd
import streamlit as st

from backend.rating_policy import rating_with_feedback
from backend.review_validation import review_error

API = os.environ.get("API_URL", "http://127.0.0.1:8010")

st.set_page_config(
    page_title="Psychology of Refurbished Electronics Reviews",
    page_icon=":material/psychology:",
    layout="wide",
)

st.title("Psychology of Refurbished Electronics Reviews")
st.caption(
    "A Theory-Aware Systematic Investigation of Consumer Pain Points "
    "Through Text Analytics for Refurbished Electronics."
)


def call_api(method: str, path: str, **kwargs):
    """Send an HTTP request to FastAPI and surface user-friendly status on errors."""
    try:
        response = httpx.request(method, API + path, timeout=180, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        if exc.response.headers.get("content-type", "").startswith("application/json"):
            detail = exc.response.json().get("detail", "Check your input.")
            if isinstance(detail, list):
                detail = "; ".join(
                    err.get("msg", str(err)).removeprefix("Value error, ")
                    for err in detail if isinstance(err, dict)
                )
            st.warning(str(detail), icon=":material/warning:")
        else:
            st.error("Backend error. Check the FastAPI terminal.", icon=":material/error:")
        if exc.response.status_code == 422:
            # Invalid input must not continue to another predictor or render old results.
            st.stop()
    except httpx.RequestError:
        st.error("Start the FastAPI backend on port 8010.", icon=":material/error:")
    return None


def format_rules_table(rows: list[dict], *, construct_label: str) -> pd.DataFrame:
    """Prepare precomputed Apriori rule rows for projector-readable display."""
    table = pd.DataFrame(rows).copy()
    table["Significant_BH"] = table["Significant_BH"].map({True: "Yes", False: "No"})
    table["P_value"] = table["P_value"].map(lambda x: f"{float(x):.3g}")
    table["P_adjusted_BH"] = table["P_adjusted_BH"].map(lambda x: f"{float(x):.3g}")
    return table.rename(columns={"Constructs": construct_label})


rating_tab, review_tab = st.tabs(["Explore a rating", "Analyze a review"])

with rating_tab:
    st.markdown(
        "**Dataset-level research associations (`Rating → Psychological Constructs`)** — "
        "precomputed Apriori rules (minimum 1% support, 50% confidence) mined from fully labelled reviews. "
        "These patterns describe group-level co-occurrence in the research dataset, not predictions about an individual review."
    )

    rating = st.select_slider(
        "Customer rating",
        options=[1, 2, 3, 4, 5],
        value=4,
        key="selected_rating",
    )

    result = call_api("GET", f"/ratings/{rating}")
    if result:
        st.subheader("Patterns observed for this rating", icon=":material/analytics:")

        included = result["included"]
        total = result["total"]
        sample_size = result.get("mining_sample_size")
        individual = result["individual"]
        combinations = result["combinations"]
        all_rules = individual + combinations
        significant_count = sum(1 for r in all_rules if r.get("Significant_BH"))

        col_rating, col_reviews, col_rules = st.columns(3)
        col_rating.metric(
            "Selected rating",
            f"{result['rating']} / 5",
            border=True,
            height="stretch",
        )
        if included is not None and total is not None:
            coverage_pct = (100.0 * included / total) if total else 0.0
            col_reviews.metric(
                "Fully labelled reviews included",
                f"{included:,} / {total:,}",
                delta=f"{coverage_pct:.1f}% of Rating {rating} reviews",
                delta_color="off",
                border=True,
                height="stretch",
            )
        else:
            col_reviews.metric(
                "Fully labelled reviews included",
                "0",
                border=True,
                height="stretch",
            )
        col_rules.metric(
            "Qualifying rules (ranked by lift)",
            f"{len(all_rules)}",
            delta=f"{significant_count} significant after BH correction",
            delta_color="off",
            border=True,
            height="stretch",
        )

        if included is not None and sample_size is not None:
            st.caption(
                f"Support is computed across all {sample_size:,} fully labelled reviews; "
                f"confidence is computed across the {included:,} fully labelled reviews at Rating {rating}."
            )
        if result.get("is_display_snapshot"):
            st.info(
                f"Loaded verified rounded display snapshot from `results/{result['source_file']}` "
                "because the full-precision CSV was not found.",
                icon=":material/info:",
            )

        column_config = {
            "Individual construct": st.column_config.TextColumn("Individual construct", width="medium"),
            "Construct combination": st.column_config.TextColumn("Construct combination", width="medium"),
            "Support_count": st.column_config.NumberColumn("Matching reviews", format="%,d"),
            "Support": st.column_config.NumberColumn("Support", format="percent"),
            "Confidence": st.column_config.NumberColumn("Confidence", format="percent"),
            "Lift": st.column_config.NumberColumn("Lift", format="%.3f"),
            "P_value": st.column_config.TextColumn("Raw p-value"),
            "P_adjusted_BH": st.column_config.TextColumn("BH-adjusted p-value"),
            "Significant_BH": st.column_config.TextColumn("Significant"),
            "Cramers_V": st.column_config.NumberColumn("Cramér’s V", format="%.3f"),
            "Strength": st.column_config.TextColumn("Association strength"),
        }

        for section_title, key, construct_col, empty_msg in [
            (
                "Individual constructs",
                "individual",
                "Individual construct",
                "No individual construct rule met both baseline thresholds (1% support and 50% confidence).",
            ),
            (
                "Construct combinations",
                "combinations",
                "Construct combination",
                "No construct combination qualified under both baseline thresholds (1% support and 50% confidence).",
            ),
        ]:
            st.markdown(f"#### {section_title}")
            rows = result[key]
            if rows:
                df = format_rules_table(rows, construct_label=construct_col)
                st.dataframe(
                    df,
                    column_config=column_config,
                    hide_index=True,
                    alt=f"{section_title} associated with Rating {rating}, ranked by lift",
                )
            else:
                st.info(empty_msg, icon=":material/info:")

with review_tab:
    with st.form("review"):
        text = st.text_area(
            "Enter a product review", max_chars=20000, height=160,
            help="The analyzer supports reviews written in English.",
            placeholder="The phone arrived in good condition, but the battery drains quickly.",
        )
        submitted = st.form_submit_button(
            "Analyze review", type="primary", icon=":material/search:",
        )

    if submitted:
        st.session_state.pop("review_rating", None)
        st.session_state.pop("rating_adjustment", None)
        st.session_state.pop("direct_constructs", None)
        error = review_error(text) if text.strip() else "Enter a review first."
        if error:
            st.warning(error, icon=":material/warning:")
        else:
            prediction = call_api("POST", "/predict-rating", json={"text": text})
            if prediction:
                # A running server from before this update only returns the raw rating.
                if "adjustment" not in prediction:
                    prediction = rating_with_feedback(text, prediction["predicted_rating"])
                st.session_state.review_rating = prediction["predicted_rating"]
                if "adjustment" in prediction:
                    st.session_state.rating_adjustment = prediction
            with st.spinner("Classifying review sentences..."):
                direct = call_api("POST", "/reviews", json={"text": text})
            if direct is not None:
                st.session_state.direct_constructs = direct

    direct = st.session_state.get("direct_constructs")
    if direct is not None:
        st.subheader("Constructs predicted from the review text")
        st.caption(f"Sentence-level classifier | Sentences analyzed: {direct['sentence_count']}")
        if direct["constructs"]:
            evidence = [
                {"Construct": item["name"], "Supporting sentence": sentence}
                for item in direct["constructs"]
                for sentence in item["sentences"]
            ]
            st.dataframe(pd.DataFrame(evidence), hide_index=True,
                         alt="Predicted constructs and the review sentences supporting each prediction")
        else:
            st.info("No sentence reached a construct's prediction threshold.")
    predicted = st.session_state.get("review_rating")
    if predicted is not None:
        adjustment = st.session_state.get("rating_adjustment")
        label = "Adjusted star estimate" if adjustment else "Predicted star rating"
        st.metric(label, f"{predicted} / 5")
        if adjustment:
            reason = (
                "The review includes both praise and a reported problem."
                if adjustment["adjustment"] == "mixed_feedback"
                else "The review reports a product problem."
            )
            st.caption(
                f"{reason} The model predicted {adjustment['model_rating']} stars. "
                f"A review rule capped the estimate at {predicted} stars."
            )
        associations = call_api("GET", f"/ratings/{predicted}")
        if associations is not None:
            st.subheader(f"Psychological constructs associated with {predicted}-star reviews")
            st.caption(
                "These associations come from labelled reviews with this rating. "
                "Confidence is the share of those reviews containing the construct or combination."
            )
            for key, label in [("individual", "Individual constructs"),
                               ("combinations", "Construct combinations")]:
                st.markdown(f"#### {label}")
                rows = associations[key]
                if rows:
                    table = pd.DataFrame(rows)[["Constructs", "Support_count", "Confidence", "Lift"]]
                    st.dataframe(
                        table, hide_index=True,
                        column_config={
                            "Support_count": "Matching reviews",
                            "Confidence": st.column_config.NumberColumn(format="percent"),
                            "Lift": st.column_config.NumberColumn(format="%.3f"),
                        },
                        alt=f"{label} associated with {predicted}-star reviews, ranked by lift",
                    )
                else:
                    st.info(f"No qualifying rules for {label.lower()} at this rating.")
