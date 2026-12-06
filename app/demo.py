"""Streamlit demo: paste any domain, hostname or URL and see every saved detector's verdict (spec stories 64-68).

Usage: streamlit run app/demo.py

Layout only. What is shown comes from dga.demo, which uses the pipeline's own extraction, features and scoring.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from dga.demo import EXAMPLES, classify, load_saved_detectors
from dga.evaluation import TARGET_FPR

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = EXAMPLES[0].input


@st.cache_resource
def saved_detectors(files: tuple):
    """Loaded once per set of model and result files: a model trained or evaluated later shows up on the next run."""
    return load_saved_detectors(ROOT / "models", ROOT / "results")


def saved_files() -> tuple:
    paths = [*(ROOT / "models").glob("*.joblib"), *(ROOT / "results").glob("*.json")]
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in paths))


def verdict_text(flagged: bool | None) -> str:
    if flagged is None:
        return "no operating point (run scripts/04_evaluate.py)"
    return "flagged: DGA domain" if flagged else "not flagged"


st.set_page_config(page_title="DGA Detector", layout="wide")
st.title("DGA Detector")
st.write(
    "Paste any domain, hostname or URL. Every model sees only its **domain label**: subdomains and the public "
    "suffix are removed first, exactly as in training."
)

saved = saved_detectors(saved_files())
if not saved:
    st.error("No saved detectors in models/. Train one first: `python scripts/03_train.py len 1`.")
    st.stop()

def use_example(text: str) -> None:
    st.session_state["raw"] = text


st.write("Or try an example:")
for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    column.button(example.button, on_click=use_example, args=(example.input,), use_container_width=True)

raw = st.text_input("Domain, hostname or URL", placeholder=EXAMPLE, key="raw")
picked = next((e for e in EXAMPLES if e.input == raw), None)
if picked is not None:
    st.caption(f"**{picked.button}:** {picked.caption}")
result = classify(raw, saved)
if isinstance(result, str):
    if raw.strip():
        st.warning(result)
    else:
        st.info(f"Paste something to classify, for example `{EXAMPLE}`.")
    st.stop()

label_column, suffix_column = st.columns(2)
label_column.metric("Domain label (what the models see)", result.extracted.domain_label)
suffix_column.metric("Public suffix (removed, never a model input)", result.extracted.public_suffix)

st.subheader("Scores")
st.caption(
    f"Score: the model's probability that this is a DGA domain. It is flagged when the score is above the model's "
    f"operating point, frozen on the validation set at FPR = {TARGET_FPR:.1%}."
)
st.dataframe(
    pd.DataFrame(
        {
            "Model": v.saved.display_name,
            "Seed": v.saved.seed,
            "Score": v.score,
            "Operating point": v.saved.threshold,
            "Verdict": verdict_text(v.flagged),
        }
        for v in result.verdicts
    ),
    hide_index=True,
    # Tall enough for every row (35 px each, plus the header), so no detector is hidden behind an inner scroll.
    height=(len(result.verdicts) + 1) * 35 + 3,
    column_config={
        "Score": st.column_config.NumberColumn(format="%.4f"),
        "Operating point": st.column_config.NumberColumn(format="%.4f"),
    },
)

if result.features:
    st.subheader("Feature values")
    st.write(
        "Random Forest and XGBoost use all eight. The entropy-only baseline uses only entropy; its feature step "
        "computes the rest for display."
    )
    features = pd.DataFrame(result.features)
    if features.nunique(axis=1).eq(1).all():
        # Every feature step fitted its bigram model on the same training split, so the values usually agree.
        st.caption(f"The eight engineered features, the same in every model with a feature step ({', '.join(features)}).")
        features = features.iloc[:, [0]].set_axis(["Value"], axis=1)
    else:
        st.caption("The eight engineered features, per model with a feature step.")
    st.dataframe(features, column_config={c: st.column_config.NumberColumn(format="%.4f") for c in features})
