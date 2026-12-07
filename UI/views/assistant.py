"""Stakeholder page: what a financial analyst or an individual investor sees
(proposal Section 4.4 and Appendix A). Plain language first, no dataset or model
choices, no reference labels. Each statement shows whether the cited source backs
it, why, and the evidence. The reader can say when something looks wrong, and can
download a record of the check."""
from __future__ import annotations

import json
import time
import uuid

import streamlit as st

from claimcheck_ui import engine as E
from claimcheck_ui.look import deberta, esc, html_block, md, passage_html, style

style()
html_block("<style>.block-container { max-width: 1000px; }</style>")
ss = st.session_state
ss.setdefault("session", uuid.uuid4().hex[:12])

ICON = {E.SUPPORTED: "✓", E.UNSUPPORTED: "✕", E.UNCERTAIN: "?"}


@st.cache_resource(show_spinner="Loading examples ...")
def demos() -> list[E.Example]:
    return E.demo_examples()


# --------------------------------------------------------------------------- header
html_block("""
<div class="cc-hero">
  <h1>Check an AI answer before you rely on it</h1>
  <p>ClaimCheck splits an AI-generated financial answer into statements and checks each one against the source it
  cites. It shows you what needs a second look. The final decision is yours.</p>
</div>
<div class="cc-steps">
  <span class="cc-step"><b>1</b>Add the answer and its source</span>
  <span class="cc-step"><b>2</b>Each statement is checked</span>
  <span class="cc-step"><b>3</b>Review what needs your attention</span>
</div>
""")

# --------------------------------------------------------------------------- input
ex: E.Example | None = None
with st.container(border=True, key="card-s-input"):
    top = st.columns([2, 1], vertical_alignment="center")
    how = top[0].segmented_control("Answer", ["Try an example", "Paste your own"], default="Try an example",
                                   label_visibility="collapsed") or "Try an example"
    technical = top[1].toggle("Show technical details", help="For analysts: the rule, score and verifier behind each "
                                                             "result.")
    if how == "Try an example":
        items = demos()
        by_id = {x.id: x for x in items}
        pick = st.selectbox("Question", list(by_id), format_func=lambda i: by_id[i].question[:1].upper() + by_id[i].question[1:])
        ex = by_id[pick]
        st.caption(f"Source: {ex.source.replace('(validation)', '').strip()}")
    else:
        with st.form("s-paste", border=False):
            q = st.text_input("Question (optional)", placeholder="What was Campbell's total revenue in fiscal 2024?")
            a = st.text_area("The AI answer", height=110,
                             placeholder="Campbell's total revenue for fiscal 2024 was $5.26 billion.")
            p = st.text_area("The source it cites (paste the passage, one line or sentence per line)", height=140,
                             placeholder="Meals & Beverages segment revenue for fiscal 2024: $5,258 million.\n"
                                         "Total revenues for fiscal 2024: $9,636 million.")
            if st.form_submit_button("Check this answer", type="primary", icon=":material/verified_user:"):
                missing = E.missing_input(a, p)
                if missing:
                    st.warning(missing)
                else:
                    ss.s_custom = E.custom_example(a, p, q)
        ex = ss.get("s_custom")

if ex is None:
    st.info("Paste an AI answer and the source it cites, then press **Check this answer**.")
    st.stop()

ok, off_reason = E.deberta_status()
key = ("s", ex.id, ok, ex.answer, tuple(ex.passage))
if ss.get("s_key") != key:
    with st.spinner("Checking each statement ..."):
        res = deberta().verify(ex) if ok else E.verify_baseline(ex)
    ss.update(s_key=key, s_result=res, s_shown_at=time.time())
res: E.Result = ss.s_result
sm = E.summary(res)
rid = f"{abs(hash(key)):x}"

# --------------------------------------------------------------------------- verdict
st.write("")
if ex.question:
    html_block(f'<div class="cc-kicker">Question</div><div class="cc-claimtext">{esc(ex.question[:1].upper() + ex.question[1:])}</div>')

cnt = sm["counts"]
parts = [f"{cnt[E.UNSUPPORTED]} not backed by the source" if cnt[E.UNSUPPORTED] else "",
         f"{cnt[E.UNCERTAIN]} can't be confirmed from the source" if cnt[E.UNCERTAIN] else "",
         f"{cnt[E.SUPPORTED]} backed by the source" if cnt[E.SUPPORTED] else ""]
good = sm["needs_check"] == 0
html_block(f'<div class="cc-verdict {"cc-v-ok" if good else "cc-v-warn"}">'
           f'<div class="cc-vicon">{"✓" if good else "!"}</div>'
           f'<div><h3>{esc(sm["headline"])}</h3><p>{esc(" · ".join(x for x in parts if x))}</p></div></div>')
st.write("")
html_block(f'<div class="cc-note"><b>Keep in mind.</b> {esc(E.OMISSION_NOTE)} "Backed by the source" means the cited '
           'source supports the statement, not that the statement is true.</div>')
st.write("")

# --------------------------------------------------------------------------- the answer
with st.container(border=True, key="card-s-answer"):
    out, pos = [], 0
    for c in res.claims:
        out.append(esc(ex.answer[pos:c.start]))
        out.append(f'<span class="cc-claim cc-{c.label}">{esc(ex.answer[c.start:c.end])}<sup>{c.index + 1}</sup></span>')
        pos = c.end
    out.append(esc(ex.answer[pos:]))
    html_block('<div class="cc-kicker" style="margin-bottom:.3rem">The answer you are checking</div>'
               f'<div class="cc-answer">{"".join(out).replace(chr(10), "<br>")}</div>')
    html_block('<div class="cc-legend" style="margin-top:.4rem">'
               '<span><span class="cc-dot" style="background:var(--cc-uns)"></span>Not backed</span>'
               '<span><span class="cc-dot" style="background:var(--cc-unc)"></span>Can\'t tell</span>'
               '<span><span class="cc-dot" style="background:var(--cc-sup)"></span>Backed</span></div>')


# --------------------------------------------------------------------------- statements
def statement(c: E.ClaimResult) -> None:
    with st.container(border=True, key=f"card-s-stmt-{rid}-{c.index}"):
        html_block(f'<div class="cc-stmt"><div class="cc-icon cc-i-{c.label}">{ICON[c.label]}</div><div>'
                   f'<div class="cc-status cc-s-{c.label}">Statement {c.index + 1} · {E.STATUS[c.label]}</div>'
                   f'<div class="cc-stext">{esc(c.text)}</div>'
                   f'<div class="cc-plainwhy">{esc(E.plain_reason(c))}</div></div></div>')
        if c.evidence:
            first = res.lines[c.evidence[0]]
            more = "".join(f'<br><span style="opacity:.75">{esc(res.lines[i])}</span>' for i in c.evidence[1:2])
            html_block(f'<div class="cc-quote"><small>From the source</small>{esc(first)}{more}</div>')
        else:
            html_block('<div class="cc-quote"><small>From the source</small>Nothing in the source matches this '
                       'statement.</div>')
        if technical:
            if not ok:
                st.caption(f":orange[DeBERTa is not loaded ({off_reason}), so the rule-based baseline checked this.]")
            st.caption(f"{res.verifier} · {res.score_name}: {c.score:.2f}"
                       + (f" · rule `{c.rule}`" if c.rule else "") + f"  \n{md(c.explanation)}")

        b1, b2, _ = st.columns([1.2, 1.4, 2.4])
        with b1.popover("Full source", icon=":material/article:", width="stretch"):
            st.markdown("**The cited source**")
            st.caption("Highlighted: the lines this result is based on.")
            html_block(passage_html(res.lines, c.evidence))
        with b2.popover("Something wrong?", icon=":material/flag:", width="stretch"):
            with st.form(f"s-fb-{rid}-{c.index}", border=False, clear_on_submit=True):
                choice = st.radio("What do you think?", ["I agree with this result", "I disagree with this result",
                                                         "I need more evidence"], index=None)
                better = st.multiselect("Better evidence from the source (optional)", range(len(res.lines)),
                                        format_func=lambda i: f"{i + 1}. {res.lines[i][:80]}")
                why = st.text_area("Tell us why (optional)", height=70)
                if st.form_submit_button("Send", type="primary"):
                    if choice is None:
                        st.warning("Choose one option first.")
                    else:
                        judgment = {"I agree with this result": "Agree", "I disagree with this result": "Disagree"}.get(
                            choice, "Need more evidence")
                        rec = E.feedback_record(ss.session, ex, res, c, "stakeholder", judgment, list(better), why,
                                                time.time() - ss.s_shown_at)
                        rec["agrees_with_label"] = {"Agree": True, "Disagree": False}.get(judgment)
                        E.save_feedback(rec)
                        st.success("Thank you. Your feedback is checked against the original filing before "
                                   "anything changes.")


attention = [c for c in res.claims if c.label != E.SUPPORTED]
backed = [c for c in res.claims if c.label == E.SUPPORTED]
st.write("")
if attention:
    st.markdown(f"#### Needs your attention ({len(attention)})")
    for c in attention:
        statement(c)
if backed:
    st.write("")
    with st.expander(f"Backed by the source ({len(backed)})", expanded=not attention, icon=":material/check_circle:"):
        for c in backed:
            statement(c)

# --------------------------------------------------------------------------- record and footer
st.write("")
record = E.verification_record(ex, res)
d1, d2 = st.columns([1, 2], vertical_alignment="center")
d1.download_button("Download a record of this check", json.dumps(record, indent=2, ensure_ascii=False),
                   file_name=f"claimcheck_record_{ex.id}.json", mime="application/json", icon=":material/download:",
                   width="stretch")
d2.caption("The record lists every statement, its result, the reason and the evidence, with the checker version. "
           "It contains no personal details.")
st.divider()
html_block(f'<div class="cc-footnote">Checked by <b>{esc(res.verifier)}</b>. ClaimCheck is a research prototype '
           'and does not give investment advice. It checks statements against the source the answer cites; it does '
           'not check whether that source is complete or current. Feedback is stored without personal details and '
           'never changes a result directly.</div>')
