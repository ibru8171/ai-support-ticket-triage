"""Streamlit app: AI triage and reply drafting for customer-support tickets."""
import pandas as pd
import streamlit as st

from ticketai import CATEGORIES, TicketClassifier, draft_reply, generate_tickets
from ticketai.llm import llm_available

st.set_page_config(page_title="AI Support Ticket Triage", page_icon="🎧", layout="wide")


@st.cache_resource
def default_model():
    return TicketClassifier()


model = st.session_state.get("custom_model") or default_model()

st.title("🎧 AI Support Ticket Triage")
st.caption("Classifies tickets, sets priority and SLA, routes them to the right team and drafts a reply.")

with st.sidebar:
    st.subheader("Model")
    st.write(f"Accuracy on unseen wording: **{model.metrics['accuracy']}**")
    st.write("Claude: " + ("✅ on" if llm_available() else "⚪ off (local model + templates)"))
    if "custom_model" in st.session_state:
        st.success("Using the model trained on your tickets")
        if st.button("Reset to default model"):
            del st.session_state["custom_model"]
            st.rerun()

single, batch, train = st.tabs(["Single ticket", "Batch triage (CSV)", "Train on your tickets"])

with single:
    ticket = st.text_area("Customer message", height=140,
                          value="Hi, I was charged twice for my Premium subscription and my bank shows "
                                "both payments. This is very frustrating, please fix it today.")
    use_llm = st.toggle("Use Claude for classification", value=llm_available(), disabled=not llm_available())
    if st.button("Triage", type="primary", disabled=not ticket.strip()):
        with st.spinner("Triaging..."):
            result = model.triage(ticket, use_llm=use_llm)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Category", result.category.replace("_", " ").title())
        c2.metric("Priority", result.priority, f"SLA {result.sla_hours}h", delta_color="off")
        c3.metric("Sentiment", result.sentiment.title())
        c4.metric("Route to", result.team)
        st.caption(f"Classified by: {result.source}"
                   + (f" · confidence {result.confidence:.0%}" if result.source != "Claude" else ""))
        if result.summary:
            st.info(result.summary)
        st.write("**Why this priority:** " + "; ".join(result.reasons))
        with st.spinner("Drafting reply..."):
            reply, source = draft_reply(ticket, result)
        st.subheader(f"Suggested reply ({source}) - review before sending")
        st.text_area("Reply", reply, height=220)

with batch:
    st.write("Upload a CSV with a `text` column (one ticket per row). Batch triage uses the local "
             "model, so it is fast and free.")
    demo = pd.DataFrame({"text": generate_tickets(per_template=1, seed=3)
                         .query("template != 'keywords'")["text"].tolist()})
    st.download_button("Download a sample CSV", demo.to_csv(index=False), "sample_tickets.csv")
    upload = st.file_uploader("Tickets CSV", type="csv", key="batch")
    if upload is not None:
        frame = pd.read_csv(upload)
        if "text" not in frame:
            st.error("The CSV needs a 'text' column.")
        else:
            results = model.triage_many(frame["text"].fillna("").tolist())
            c1, c2 = st.columns(2)
            c1.bar_chart(results["category"].value_counts())
            c2.bar_chart(results["priority"].value_counts().sort_index())
            st.dataframe(results, width="stretch", hide_index=True)
            st.download_button("Download triaged tickets", results.to_csv(index=False), "triaged_tickets.csv")

with train:
    st.write("Upload your own labelled tickets as a CSV with `text` and `category` columns. "
             "Categories must be one of: " + ", ".join(f"`{c}`" for c in CATEGORIES))
    labelled = st.file_uploader("Labelled tickets CSV", type="csv", key="train")
    if labelled is not None and st.button("Train model"):
        try:
            custom = TicketClassifier(pd.read_csv(labelled))
        except (ValueError, KeyError) as exc:
            st.error(f"Could not train: {exc}")
        else:
            st.session_state["custom_model"] = custom
            st.success(f"Trained. Hold-out accuracy: {custom.metrics['accuracy']}")
            st.rerun()
