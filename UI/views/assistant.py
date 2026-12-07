"""Stakeholder page: what a financial analyst or an individual investor sees
(proposal Section 4.4 and Appendix A). Plain language, no dataset or model choices,
no reference labels.

Layout: a top bar (example or paste, record download, options), count tiles, then the
answer as clickable statements on the left and the selected statement on the right:
its status, the reason, the source with the deciding line highlighted, and one-click
feedback."""
from __future__ import annotations

import json
import time
import uuid

import streamlit as st

from claimcheck_ui import engine as E
from claimcheck_ui.look import LABEL_ICON, deberta, esc, html_block, md, meter, passage_html, style

style()
html_block("<style>.block-container { max-width: 1260px; padding-top: 1.6rem; }</style>")
ss = st.session_state
ss.setdefault("session", uuid.uuid4().hex[:12])
ss.setdefault("s_reviewed", {})

SHORT = {E.SUPPORTED: "Backed", E.UNSUPPORTED: "Not backed", E.UNCERTAIN: "Can't tell"}


@st.cache_resource(show_spinner="Loading examples ...")
def demos() -> list[E.Example]:
    return E.demo_examples()


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def paste_form() -> None:
    """Your own question, the AI's answer to it, and the source the answer cites. ClaimCheck does
    not write answers itself: it checks an answer you got from an AI assistant."""
    with st.form("s-paste", border=False):
        q = st.text_input("Your question", placeholder="e.g. What was Campbell's total revenue in fiscal 2024?")
        cols = st.columns(2)
        a = cols[0].text_area("The AI's answer", height=130,
                              placeholder="Paste what the AI assistant answered, e.g.\n"
                                          "Campbell's total revenue for fiscal 2024 was $5.26 billion.")
        p = cols[1].text_area("The source it cites", height=130,
                              placeholder="Paste the filing text the answer relies on, e.g.\n"
                                          "Meals & Beverages segment revenue for fiscal 2024: $5,258 million.\n"
                                          "Total revenues for fiscal 2024: $9,636 million.")
        if st.form_submit_button("Check this answer", type="primary", icon=":material/verified_user:"):
            missing = E.missing_input(a, p)
            if missing:
                st.warning(missing)
            else:
                ss.s_custom = E.custom_example(a, p, q)
                st.rerun()


# --------------------------------------------------------------------------- top bar
ok, off_reason = E.deberta_status()
bar = st.columns([2.3, 2.0, 2.6, 1.0, 1.2], vertical_alignment="center")
bar[0].html('<div class="cc-brand"><span class="cc-logo">✓</span><div><b>ClaimCheck</b>'
            '<small>Check AI answers against their source</small></div></div>')
how = bar[1].segmented_control("Answer", ["Example", "Ask your own"], default="Example",
                               label_visibility="collapsed", key="s-how") or "Example"
ex: E.Example | None = None
if how == "Example":
    by_id = {x.id: x for x in demos()}
    pick = bar[2].selectbox("Question", list(by_id), format_func=lambda i: cap(by_id[i].question),
                            label_visibility="collapsed")
    ex = by_id[pick]
else:
    ex = ss.get("s_custom")
with bar[4].popover("Options", icon=":material/tune:", width="stretch"):
    technical = st.toggle("Technical details", help="The verifier, score and rule behind each result.")
    st.caption(f"Checker: {'DeBERTa-v3-large, seed ' + E.DEBERTA_SEED if ok else 'rule-based baseline'}"
               + ("" if ok else f"  \n:orange[DeBERTa is not loaded: {off_reason}]"))

if how != "Example":
    st.write("")
    with st.container(border=True, key="card-s-input"):
        paste_form()
    if ex is None:
        st.stop()

key = ("s", ex.id, ok, ex.answer, tuple(ex.passage))
if ss.get("s_key") != key:
    with st.spinner("Checking each statement ..."):
        res = deberta().verify(ex) if ok else E.verify_baseline(ex)
    ss.update(s_key=key, s_result=res, s_shown_at=time.time())
res: E.Result = ss.s_result
rid = f"{abs(hash(key)):x}"
record = E.verification_record(ex, res)
bar[3].download_button("Record", json.dumps(record, indent=2, ensure_ascii=False), icon=":material/download:",
                       file_name=f"claimcheck_record_{ex.id}.json", mime="application/json", width="stretch",
                       help="Every statement with its result, reason, evidence and the checker version. "
                            "No personal details.")
if not res.claims:
    st.warning("The answer has no statements to check.")
    st.stop()

# --------------------------------------------------------------------------- tiles
sm = E.summary(res)
cnt, n, need = sm["counts"], len(res.claims), sm["needs_check"]
tone = "ok" if need == 0 else "warn"
tiles = "".join(f'<div class="cc-tile"><div class="cc-tnum cc-s-{lab}">{cnt[lab]}</div>'
                f'<div class="cc-tlab">{SHORT[lab]}</div></div>' for lab in (E.UNSUPPORTED, E.UNCERTAIN, E.SUPPORTED))
html_block(f'<div class="cc-tiles"><div class="cc-tile cc-tmain cc-t-{tone}">'
           f'<div class="cc-tnum">{need}<span>/{n}</span></div>'
           f'<div class="cc-tlab">{"statements need a second look" if need else "every statement is backed"}</div>'
           f'</div>{tiles}</div>')
if ex.question:
    html_block(f'<div class="cc-q"><span>Q</span>{esc(cap(ex.question))}</div>')

# --------------------------------------------------------------------------- selection
sel_key = f"s-sel-{rid}"
if sel_key not in ss:
    ss[sel_key] = next((c.index for c in res.claims if c.label != E.SUPPORTED), 0)


def select(i: int) -> None:
    ss[sel_key] = i


def send(c: E.ClaimResult, judgment: str) -> None:
    evk, nk = f"s-ev-{rid}-{c.index}", f"s-note-{rid}-{c.index}"
    rec = E.feedback_record(ss.session, ex, res, c, "stakeholder", judgment, list(ss.get(evk) or []),
                            ss.get(nk) or "", time.time() - ss.s_shown_at)
    rec["label_shown"] = c.label
    rec["agrees_with_label"] = {"Agree": True, "Disagree": False}.get(judgment)
    E.save_feedback(rec)
    ss.s_reviewed[(rid, c.index)] = judgment
    st.toast("Thanks. Feedback is checked against the original filing before anything changes.",
             icon=":material/check:")
    todo = [x.index for x in res.claims if x.label != E.SUPPORTED and (rid, x.index) not in ss.s_reviewed]
    if todo:
        ss[sel_key] = todo[0]


c = res.claims[ss[sel_key]]
left, right = st.columns([1, 1.2], gap="medium")

# --------------------------------------------------------------------------- statements (left)
with left, st.container(border=True, key="card-s-list"):
    head = st.columns([1, 1.25], vertical_alignment="center")
    head[0].markdown("**The answer**")
    show = head[1].segmented_control("Show", ["All", "Needs a look"], default="All", key=f"s-show-{rid}",
                                     label_visibility="collapsed") or "All"
    rows = [x for x in res.claims if show == "All" or x.label != E.SUPPORTED] or res.claims
    for x in rows:
        done = " ✓" if (rid, x.index) in ss.s_reviewed else ""
        st.button(f"**{x.index + 1}**  {md(x.text)}{done}", icon=LABEL_ICON[x.label], on_click=select, args=(x.index,),
                  key=f"row-{x.label}-{rid}-{x.index}{'-sel' if x.index == c.index else ''}", width="stretch")
    st.caption("Click a statement to see the source behind it.")

# --------------------------------------------------------------------------- selected statement (right)
with right, st.container(border=True, key="card-s-detail"):
    top = st.columns([3, .55, .55], vertical_alignment="center")
    top[0].html(f'<span class="cc-chip cc-chip-{c.label}">{SHORT[c.label]}</span>'
                f'<span class="cc-of">Statement {c.index + 1} of {n}</span>')
    top[1].button("", icon=":material/chevron_left:", key=f"s-prev-{rid}", on_click=select,
                  args=((c.index - 1) % n,), help="Previous statement", width="stretch")
    top[2].button("", icon=":material/chevron_right:", key=f"s-next-{rid}", on_click=select,
                  args=((c.index + 1) % n,), help="Next statement", width="stretch")
    html_block(f'<div class="cc-claimtext">{esc(c.text)}</div>'
               f'<div class="cc-why cc-why-{c.label}">{esc(E.plain_reason(c))}</div>')
    if technical:
        html_block(meter(c.score, res.thresholds, c.label))
        st.caption(f"{res.verifier} · {res.score_name}: **{c.score:.2f}**"
                   + (f" · rule `{c.rule}`" if c.rule else ""))

    st.write("")
    src = st.columns([1, 1.3], vertical_alignment="center")
    src[0].markdown("**Source**")
    view = "Whole source"
    if c.evidence:
        view = src[1].segmented_control("View", ["Evidence", "Whole source"], default="Evidence",
                                        key=f"s-view-{rid}-{c.index}", label_visibility="collapsed") or "Evidence"
    if view == "Evidence":
        html_block(passage_html(res.lines, c.evidence, c.evidence[:2]))
    else:
        if not c.evidence:
            st.caption("Nothing in the source matches this statement.")
        with st.container(height=260, border=False):
            html_block(passage_html(res.lines, c.evidence))

    st.write("")
    given = ss.s_reviewed.get((rid, c.index))
    st.markdown("**Does this result look right?**" + (f"  :green[✓ you said *{given}*]" if given else ""))
    fb = st.columns(3)
    for col, (label, icon, judgment) in zip(fb, [("Agree", ":material/thumb_up:", "Agree"),
                                                 ("Disagree", ":material/thumb_down:", "Disagree"),
                                                 ("Need more", ":material/manage_search:", "Need more evidence")]):
        col.button(label, icon=icon, key=f"s-fb-{judgment}-{rid}-{c.index}", on_click=send, args=(c, judgment),
                   width="stretch", type="primary" if given == judgment else "secondary")
    with st.expander("Add better evidence or a note (optional)", icon=":material/edit_note:"):
        st.multiselect("Better evidence from the source", range(len(res.lines)), key=f"s-ev-{rid}-{c.index}",
                       format_func=lambda i: f"{i + 1}. {res.lines[i][:80]}", placeholder="Pick source lines")
        st.text_input("Note", key=f"s-note-{rid}-{c.index}", placeholder="e.g. this is the segment, not the total")
        st.caption("Sent with your Agree / Disagree / Need more click.")

# --------------------------------------------------------------------------- footer
st.caption(f":material/info: *Backed* means the cited source supports the statement, not that it is true. "
           f"Missing context is not checked. Checked by {res.verifier}. A research prototype, not investment advice.")
