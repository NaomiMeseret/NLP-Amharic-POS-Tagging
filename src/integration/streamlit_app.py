import csv
import io

import streamlit as st

from src.integration.model_loader import load_trained_model
from src.integration.tagger import tag_sentence_detailed

st.set_page_config(
    page_title="Amharic POS Tagger",
    layout="wide",
)


@st.cache_resource
def get_model(model_dir: str):
    return load_trained_model(model_dir)


st.title("Amharic POS Tagger (HMM + Viterbi)")
st.caption("Integrated POS tagging interface — Task 4")

with st.sidebar:
    st.header("Configuration")
    model_dir = st.text_input("Model Directory", value="outputs/model")
    st.success("Decoder: `src.decoder.viterbi`")
    only_unk = st.checkbox("Show only unknown (<UNK>) words", value=False)

samples = [
    "",
    "እኔ ዛሬ ወደ ትምህርት ቤት ሄድኩ።",
    "እሷ መጽሐፍ ታነባለች።",
    "ተማሪዎቹ በክፍል ውስጥ ተወያዩ።",
]
chosen = st.selectbox("Sample sentences", options=samples)
sentence = st.text_area(
    "Input Amharic sentence",
    value=chosen or "እኔ ዛሬ ወደ ትምህርት ቤት ሄድኩ።",
    height=90,
)

if st.button("Predict POS Tags", type="primary"):
    if not sentence.strip():
        st.error("Enter an Amharic sentence first.")
    else:
        try:
            model = get_model(model_dir)
            rows = tag_sentence_detailed(sentence, model)
            unk_count = sum(1 for r in rows if r["is_unknown"])

            c1, c2, c3 = st.columns(3)
            c1.metric("Tokens", len(rows))
            c2.metric("Known", len(rows) - unk_count)
            c3.metric("Unknown (<UNK>)", unk_count)

            filtered = [r for r in rows if r["is_unknown"]] if only_unk else rows
            st.dataframe(
                [
                    {
                        "Word": r["word"],
                        "Predicted Tag": r["tag"],
                        "Status": r["status"],
                    }
                    for r in filtered
                ],
                use_container_width=True,
                hide_index=True,
            )

            buf = io.StringIO()
            writer = csv.writer(buf, delimiter="\t")
            writer.writerow(["word", "predicted_tag", "status"])
            for r in rows:
                writer.writerow([r["word"], r["tag"], r["status"]])

            st.download_button(
                label="Download TSV",
                data=buf.getvalue().encode("utf-8"),
                file_name="demo_tags.tsv",
                mime="text/tab-separated-values",
            )
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.exception(exc)