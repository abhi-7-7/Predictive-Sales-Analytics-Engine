"""Streamlit entry point. Run with streamlit run app.py."""
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from campaign import load_model, predict

st.set_page_config(page_title="Predictive Sales Analytics Engine", page_icon="📊", layout="wide")
bundle = st.cache_resource(load_model)()
report = bundle["report"]
metrics = report["combined"]

st.caption("KICKSTARTER   /   CAMPAIGN ANALYTICS")
st.title("Predictive Sales Analytics Engine")
st.subheader("Kickstarter campaign success prediction")
st.write("Explore how a campaign compares with past projects that reached or missed their funding goals.")
planner, evidence = st.tabs(["Campaign planner", "Model performance"])

with planner:
    inputs, results = st.columns([1, 1], gap="large")
    with inputs, st.container(border=True):
        st.subheader("Campaign details")
        title = st.text_input("Project title", "A field guide to urban gardens", max_chars=150)
        left, right = st.columns(2)
        groups = list(bundle["categories"])
        group = left.selectbox("Main category", groups, index=groups.index("Publishing"))
        category = right.selectbox("Category", bundle["categories"][group])
        countries = sorted(bundle["currencies"])
        country = left.selectbox("Country code", countries, index=countries.index("US"), key="country")
        currency = bundle["currencies"][country]
        goal = right.number_input(f"Funding goal ({currency})", 1, 100_000_000, 5000, step=100, key="goal")
        launch = left.date_input("Launch date", date.today())
        days = right.number_input("Duration in days", 1, 92, 30)
        st.caption("Results update as you edit. Use the campaign’s local currency.")
        st.caption("The model uses launch month and weekday. Its historical data ends in 2017.")

    with results:
        if not title.strip() or not launch:
            st.warning("Enter a title and launch date to see the prediction.")
        else:
            options = [max(1, round(goal * factor)) for factor in (0.75, 1, 1.25)]
            rows = pd.DataFrame({
                "name": title, "goal": options, "launched": launch,
                "deadline": launch + timedelta(days=days), "country": country,
                "currency": currency, "main_category": group, "category": category,
            })
            predictions = predict(bundle, rows)
            result = predictions.iloc[1]
            with st.container(border=True):
                st.caption("MODEL PREDICTION")
                st.subheader("Goal reached" if result.predicted_success else "Goal missed")
                st.progress(float(result.score))
                st.write(f"Model score **{result.score:.1%}** · Decision threshold **{bundle['threshold']:.1%}**")
                st.caption(f"Scores above the cutoff favor success. On the 2017 test set, "
                           f"{metrics['precision']:.1%} of positive predictions reached their goal. "
                           "This score is not a calibrated probability.")
            st.subheader("Compare funding goals")
            st.dataframe(pd.DataFrame({
                f"Goal ({currency})": options,
                "Score": predictions.score,
                "Prediction": predictions.predicted_success.map({True: "Reached", False: "Missed"}),
            }), column_config={"Score": st.column_config.ProgressColumn(
                format="percent", min_value=0, max_value=1)}, hide_index=True, width="stretch")
            history = bundle["history"].loc[group]
            st.caption(f"Among {int(history['size']):,} resolved {group} campaigns ending before 2016, "
                       f"{history['mean']:.1%} succeeded. Changing a goal does not guarantee a different outcome.")

with evidence:
    st.subheader("How well did the model work in 2017?")
    st.write("We trained on campaigns ending before 2016 and selected the cutoff on 2016 campaigns "
             "to balance precision and recall using F1. We then evaluated 43,419 launches from 2017.")
    for column, label in zip(st.columns(4), ["accuracy", "precision", "recall", "f1"]):
        column.metric(label.title(), f"{metrics[label]:.1%}")
    st.write("Recall measures how many actual successes we caught. Precision measures how often "
             "a prediction of success was correct.")
    st.subheader("Average precision by input")
    st.bar_chart(pd.DataFrame({"Average precision": {
        name.title(): report[name]["average_precision"]
        for name in ["baseline", "title", "structured", "combined"]
    }}), horizontal=True, color="#087E71", height=230)
    st.caption("Baseline always predicts failure. Structured inputs include funding goal, duration, "
               "title length, category, country, currency and launch timing.")
    st.subheader("Predictions by outcome")
    st.table(pd.DataFrame(metrics["confusion_matrix"], index=["Actually failed", "Actually succeeded"],
                          columns=["Predicted failure", "Predicted success"]))
    st.info("Canceled, live, undefined and suspended projects were excluded. "
            "Outcomes may differ for modern launches or underrepresented categories.")
    with st.expander("Accuracy by category"):
        st.dataframe(pd.DataFrame(report["by_category"]).T, width="stretch")
