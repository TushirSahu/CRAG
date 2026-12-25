import logging
from datetime import date

import streamlit as st

from crag import demo
from crag.agent import Answer, stream

REPO = "https://github.com/TushirSahu/CRAG"
EXAMPLES_HINT = "The recorded examples above still work."

st.set_page_config(page_title="CRAG demo", page_icon=":material/fact_check:")


@st.cache_resource(show_spinner="Reading the papers. This takes about a minute on first use.")
def get_deps():
    return demo.build_deps()


@st.cache_resource
def get_daily_limit():
    return demo.DailyLimit(demo.SETTINGS.daily_limit)


def show_answer(answer: Answer) -> None:
    if answer.status == "error":
        st.error(answer.text)
        return
    if answer.status == "abstained":
        st.info(answer.text)
    else:
        st.markdown(demo.plain(answer.text))
    if answer.status == "unverified":
        st.warning("The claim check could not run, so treat this answer with care.")
    if answer.confidence is not None:
        st.metric("Claims supported by the evidence", f"{answer.confidence:.0%}")
    if answer.docs:
        with st.expander(f"Evidence ({len(answer.docs)})"):
            for number, doc in enumerate(answer.docs, start=1):
                page = f", page {doc['page']}" if doc["page"] else ""
                st.text(f"[{number}] {doc['source']}{page}\n{doc['content']}")
                if doc["source"].startswith("https://"):
                    st.link_button("Open page", doc["source"], key=f"source-{number}")


def show_recorded(name: str) -> None:
    run = demo.load_run(demo.RECORDED / f"{name}.json")
    st.subheader(run["question"])
    st.caption(f"Recorded run, {run['recorded_at']}")
    with st.status("Steps", state="complete", expanded=True):
        for step in run["steps"]:
            st.text(step)
    show_answer(run["answer"])


def show_live(question: str) -> None:
    if not question.strip():
        st.warning("Please enter a question.")
        return
    try:
        deps = get_deps()
    except Exception:
        logging.exception("Could not start live questions")
        st.warning(f"Live questions are not available right now. {EXAMPLES_HINT}")
        return
    asked = st.session_state.get("asked", 0)
    if asked >= demo.SETTINGS.session_limit:
        st.warning(f"You have used all live questions for this visit. {EXAMPLES_HINT}")
        return
    if not get_daily_limit().take(date.today()):
        st.warning(f"Today's live questions are used up. {EXAMPLES_HINT}")
        return
    st.session_state.asked = asked + 1

    st.subheader(demo.plain(question))
    with st.status("Working", expanded=True) as status:
        for name, update in stream(question, deps, demo.SETTINGS):
            if name != "answer":
                st.text(demo.describe(name, update))
        status.update(label="Steps", state="complete")
    show_answer(update["answer"])


st.title("Ask the RAG papers")
st.write(
    "This agent checks its evidence before answering. If the papers fall short it searches "
    "the web once, and if that fails it says it doesn't know."
)
st.caption(f"Covers Self-RAG, RAPTOR, Ragas, GraphRAG, and Adaptive-RAG. [Code]({REPO})")

chosen = None
columns = st.columns(2)
for index, (name, (label, question)) in enumerate(demo.EXAMPLES.items()):
    ready = (demo.RECORDED / f"{name}.json").exists()
    if columns[index % 2].button(
        label, key=name, help=question, disabled=not ready, width="stretch"
    ):
        chosen = name

with st.form("live", border=False):
    typed = st.text_input(
        "Your question", key="question", max_chars=demo.SETTINGS.max_question_chars
    )
    submitted = st.form_submit_button("Ask", key="ask", type="primary")

if chosen:
    show_recorded(chosen)
elif submitted:
    show_live(typed)
