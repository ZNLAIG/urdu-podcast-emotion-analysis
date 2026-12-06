from pathlib import Path
from time import perf_counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from inference import EmotionPredictor


def read_episode(file):
    frame = pd.read_csv(file, encoding="utf-8-sig")
    missing = {"start_s", "transcript"} - set(frame.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)) + ".")
    if frame.empty:
        raise ValueError("The CSV contains no clips.")
    frame["start_s"] = pd.to_numeric(frame["start_s"], errors="coerce")
    invalid_time = ~np.isfinite(frame["start_s"]) | (frame["start_s"] < 0)
    if invalid_time.any():
        raise ValueError("Every start_s value must be a finite, non-negative number.")
    frame["transcript"] = frame["transcript"].fillna("").astype(str).str.strip()
    if frame["transcript"].eq("").any():
        raise ValueError("Every clip must have a transcript.")
    return frame.sort_values("start_s", kind="stable").reset_index(drop=True)


def trend_data(predictions):
    frame = predictions.assign(start_min=predictions["start_s"] / 60)
    frame["bin_min"] = (frame["start_min"] // 5).astype(int) * 5
    counts = pd.crosstab(frame["bin_min"], frame["predicted_emotion"])
    shares = counts.div(counts.sum(axis=1), axis=0).reset_index()
    return frame, shares.melt(id_vars="bin_min", var_name="emotion", value_name="share")


def charts(predictions):
    frame, shares = trend_data(predictions)
    trend = (
        alt.Chart(shares).mark_line(point=True).encode(
            x=alt.X("bin_min:Q", title="5-minute bin start (min)"),
            y=alt.Y("share:Q", title="Share of clips", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("emotion:N", title="Emotion"),
            tooltip=[alt.Tooltip("bin_min:Q", title="Start (min)"), "emotion:N",
                     alt.Tooltip("share:Q", format=".1%")],
        ).properties(height=230)
    )
    timeline = (
        alt.Chart(frame[["start_min", "predicted_emotion", "confidence"]])
        .mark_circle(size=55, opacity=0.8).encode(
            x=alt.X("start_min:Q", title="Episode time (min)"),
            y=alt.Y("predicted_emotion:N", title=None),
            color=alt.Color("predicted_emotion:N", legend=None),
            tooltip=[alt.Tooltip("start_min:Q", format=".2f", title="Time (min)"),
                     alt.Tooltip("predicted_emotion:N", title="Emotion"),
                     alt.Tooltip("confidence:Q", format=".1%")],
        ).properties(height=190)
    )
    return trend, timeline


@st.cache_resource
def load_model():
    return EmotionPredictor(Path(__file__).with_name("model.npz"))


def main():
    st.set_page_config(page_title="Urdu Podcast Emotions", layout="wide")
    st.title("Urdu Podcast Emotions")
    st.caption("Upload an episode CSV with start_s and transcript columns.")
    uploaded = st.file_uploader("Transcribed episode", type="csv")
    if uploaded is None:
        return
    try:
        data = read_episode(uploaded)
    except (ValueError, UnicodeError) as error:
        st.error(str(error))
        return

    if st.session_state.get("episode_bytes") != uploaded.getvalue():
        progress = st.progress(0, "Loading emotion model")
        start = perf_counter()
        try:
            model = load_model()
            labels, scores = model.predict(
                data["transcript"].tolist(),
                lambda done, total: progress.progress(
                    done / total, f"Processed {done:,} of {total:,} clips",
                ),
            )
        except (OSError, ImportError, RuntimeError) as error:
            progress.empty()
            st.error(f"The emotion model could not be loaded. {error}")
            return
        elapsed = perf_counter() - start
        st.session_state["predictions"] = data.assign(
            predicted_emotion=labels, confidence=scores,
        )
        st.session_state["elapsed"] = elapsed
        st.session_state["episode_bytes"] = uploaded.getvalue()
        progress.empty()

    predictions = st.session_state["predictions"]
    st.caption(f"{len(predictions):,} clips processed in {st.session_state['elapsed']:.2f} seconds")
    st.subheader("Emotion trends")
    trend, timeline = charts(predictions)
    st.altair_chart(trend, width="stretch")
    st.subheader("Clip timeline")
    st.altair_chart(timeline, width="stretch")
    st.subheader("Clip predictions")
    st.dataframe(predictions, hide_index=True, width="stretch")
    st.download_button(
        "Download predictions", predictions.to_csv(index=False).encode("utf-8-sig"),
        file_name="emotion_predictions.csv", mime="text/csv",
    )


if __name__ == "__main__":
    main()
