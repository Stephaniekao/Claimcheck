"""Main page: ask a question about a financial document and get an answer with citations,
checked statement by statement by ClaimCheck.

Offline by design: the answer quotes the document lines that best match the question
(engine.ask); no language model or network is used. For answers written by another AI
assistant, use the "Check an answer" page."""
from __future__ import annotations

import hashlib
import time
import uuid

import streamlit as st

from claimcheck_ui import engine as E
from claimcheck_ui.look import deberta, esc, html_block, md, passage_html, style

style()
html_block("<style>.block-container { max-width: 940px; padding-top: 3.6rem; padding-bottom: 6rem; }</style>")
ss = st.session_state
ss.setdefault("session", uuid.uuid4().hex[:12])
ss.setdefault("chats", {})

SHORT = {E.SUPPORTED: "Backed", E.UNSUPPORTED: "Not backed", E.UNCERTAIN: "Can't tell"}
SUGGEST = {"demo-campbell": ["What were total revenues in fiscal 2024?", "How much revenue came from Snacks?",
                             "What was Meals & Beverages segment revenue?"]}


@st.cache_resource(show_spinner="Loading documents ...")
def demos() -> list[E.Example]:
    return E.demo_examples()


@st.cache_resource(show_spinner="Loading RAGBench filings ...")
def rag_docs(subset: str) -> list[E.Example]:
    return E.ragbench_examples(subset, limit=60)


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def tidy(question: str) -> str:
    """RAGBench questions can end in a literal '\\n' marker."""
    return cap(question.replace("\\n", " ").strip().rstrip("\\").strip())


# --------------------------------------------------------------------------- sidebar: the document
with st.sidebar:
    st.markdown("### :material/description: Document")
    kind = st.radio("Ask about", ["Campbell 10-K (FY2024)", "RAGBench filing excerpt", "Your own document"],
                    label_visibility="collapsed")
    lines: list[str] = []
    suggest: list[str] = []
    if kind.startswith("Campbell"):
        d = demos()[0]
        doc_id, name, lines, suggest = d.id, d.source, d.passage, SUGGEST[d.id]
    elif kind.startswith("RAGBench"):
        if not E.ragbench_available():
            st.warning("RAGBench is not downloaded. Run `python Baseline/fetch_ragbench.py` first.")
        else:
            subset = st.segmented_control("Subset", list(E.RAG_SUBSETS), default="FinQA") or "FinQA"
            by_id = {x.id: x for x in rag_docs(subset)}
            pick = st.selectbox("Excerpt", list(by_id), format_func=lambda i: tidy(by_id[i].question)[:60])
            d = by_id[pick]
            question = tidy(d.question)
            doc_id, name, lines, suggest = d.id, f"RAGBench {subset} · {d.id}", E.readable_lines(d.passage), [question]
    else:
        up = st.file_uploader("Upload a .txt or .md file", type=["txt", "md"])
        pasted = st.text_area("or paste the text", height=150, placeholder="Paste filing text here")
        text = up.getvalue().decode("utf-8", errors="replace") if up else pasted
        lines = E.source_lines(text)
        doc_id = "own-" + hashlib.sha1(text.encode()).hexdigest()[:10]
        name = up.name if up else "Your document"
    if lines:
        with st.expander(f"View document ({len(lines)} lines)", icon=":material/article:"):
            html_block(passage_html(lines, []))
    st.divider()
    ok, off_reason = E.deberta_status()
    technical = st.toggle("Technical details", help="The checker, score and rule behind each statement.")
    st.caption(f"Checker: {'DeBERTa-v3-large, seed ' + E.DEBERTA_SEED if ok else 'rule-based baseline'}"
               + ("" if ok else f"  \n:orange[DeBERTa not loaded: {off_reason}]"))

if not lines:
    st.info("Upload or paste a document in the sidebar, then ask a question about it.", icon=":material/upload_file:")
    st.stop()

chat: list[dict] = ss.chats.setdefault(doc_id, [])
verify = deberta().verify if ok else E.verify_baseline

# --------------------------------------------------------------------------- header
head = st.columns([4, 1], vertical_alignment="center")
head[0].html(f'<div class="cc-brand"><span class="cc-logo">✓</span><div><b>ClaimCheck</b>'
             f'<small>Asking about: {esc(name)}</small></div></div>')
if chat and head[1].button("New chat", icon=":material/add_comment:", width="stretch"):
    ss.chats[doc_id] = []
    st.rerun()


def save_rating(turn: dict, key: str) -> None:
    value = ss.get(key)
    if value is None:
        return
    res: E.Result = turn["res"]
    E.save_feedback({"session": ss.session, "review_mode": "chat", "example_id": turn["ex"].id, "source": name,
                     "claim": turn["ex"].answer, "question": turn["q"], "verifier": res.verifier if res else None,
                     "label": ", ".join(c.label for c in res.claims) if res else None,
                     "user_judgment": "Helpful" if value == 1 else "Not helpful",
                     "seconds_on_page": round(time.time() - turn["t"], 1)})
    st.toast("Thanks for the feedback.", icon=":material/check:")


def answer(turn: dict, i: int) -> None:
    res: E.Result | None = turn["res"]
    if res is None or not res.claims:
        st.markdown("I couldn't find that in this document. Try other words, or open **View document** in the "
                    "sidebar to see what it covers.")
        return
    parts, cited = [], []
    for c in res.claims:
        refs = list(dict.fromkeys(c.evidence))[:2]
        cited += [r for r in refs if r not in cited]
        sup = "".join(f'<sup class="cc-cite">{r + 1}</sup>' for r in refs)
        parts.append(f'<span class="cc-claim cc-{c.label}">{esc(c.text)}</span>{sup}')
    html_block(f'<div class="cc-answer">{" ".join(parts)}</div>')
    need = len(res.needs_review())
    n = len(res.claims)
    msg = (f"ClaimCheck: {'the statement is' if n == 1 else f'all {n} statements are'} backed by the source"
           if need == 0 else f"ClaimCheck: {need} of {n} statements need a second look")
    html_block(f'<div class="cc-check cc-check-{"ok" if need == 0 else "warn"}">{"✓" if need == 0 else "!"} '
               f'{esc(msg)}</div>')
    with st.expander(f"Sources ({len(cited)})", icon=":material/format_quote:"):
        html_block(passage_html(res.lines, cited, sorted(cited)))
        for c in res.claims:
            st.caption(f"{SHORT[c.label]}: {md(E.plain_reason(c))}")
            if technical:
                st.caption(f"{res.verifier} · score {c.score:.2f}" + (f" · rule `{c.rule}`" if c.rule else ""))
    key = f"rate-{doc_id}-{i}"
    st.feedback("thumbs", key=key, on_change=save_rating, args=(turn, key))


# --------------------------------------------------------------------------- conversation
if not chat:
    st.write("")
    html_block(f'<div class="cc-welcome"><h2>What would you like to know?</h2>'
               f'<p>Ask about <b>{esc(name)}</b>. Answers quote the document with numbered citations, and '
               f'ClaimCheck checks every statement against it.</p></div>')
    if suggest:
        def use_suggestion() -> None:
            ss.pending_q = ss.get(f"sug-{doc_id}")
            ss[f"sug-{doc_id}"] = None
        st.pills("Try asking", suggest, key=f"sug-{doc_id}", on_change=use_suggestion, label_visibility="collapsed")
    st.page_link("views/assistant.py", label="Got an answer from another AI assistant? Check it here",
                 icon=":material/verified_user:")

for i, turn in enumerate(chat):
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(md(turn["q"]))
    with st.chat_message("assistant", avatar=":material/fact_check:"):
        answer(turn, i)

q = st.chat_input("Ask a question about this document")
q = q or ss.pop("pending_q", None)
if q:
    with st.spinner("Finding the answer and checking it ..."):
        ex, res, picked = E.ask(q, lines, name, verify)
    chat.append({"q": q, "ex": ex, "res": res, "picked": picked, "t": time.time()})
    st.rerun()
