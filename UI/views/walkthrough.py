"""Walkthrough page: run one volunteer through their assigned answers (Data/Walkthrough).

The facilitator picks the participant ID. Each assigned answer is shown in its condition:
"source only" (no ClaimCheck labels, scores or highlights) or "source + ClaimCheck". The
participant marks every statement Correct / Wrong / Not sure; the time per answer runs from
when the answer appears to Submit. At the end the records are scored against the answer key
(never shown) and saved in walkthrough_record_template.csv format."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from claimcheck_ui import engine as E
from claimcheck_ui.look import badge, deberta, esc, html_block, passage_html, style

style()
html_block("<style>.block-container { max-width: 1300px; padding-top: 2.4rem; }</style>")
ss = st.session_state

if not E.walkthrough_available():
    st.warning("The walkthrough files are missing. `git pull` to get `Data/Walkthrough/`.")
    st.stop()


@st.cache_resource(show_spinner="Loading the walkthrough ...")
def load() -> tuple[dict, dict]:
    return E.walkthrough_answers(), E.walkthrough_assignment()


answers, plan = load()
ok, off_reason = E.deberta_status()
verify = deberta().verify if ok else E.verify_baseline
wt = ss.get("wt")

# --------------------------------------------------------------------------- setup (facilitator)
if wt is None:
    html_block('<div class="cc-welcome" style="margin-top:1rem"><h2>Walkthrough</h2>'
               '<p>For the facilitator: choose the participant, then hand over the laptop.</p></div>')
    _, mid, _ = st.columns([1, 1.6, 1])
    with mid, st.container(border=True, key="card-wt-setup"):
        pid = st.selectbox("Participant", list(plan))
        tasks = plan[pid]
        st.caption(" · ".join(f"{t['answer_id']}: {'with ClaimCheck' if t['condition'] == E.WITH_AI else 'source only'}"
                              for t in tasks))
        done = (E.WALKTHROUGH_OUT / f"{pid}_records.csv").exists()
        if done:
            st.warning(f"{pid} already has saved records. Starting again overwrites them.")
        consent = st.checkbox("The participant has agreed to take part")
        st.caption(f"Checker: {'DeBERTa seed ' + E.DEBERTA_SEED if ok else 'rule-based baseline'} · "
                   f"thresholds: {E.WALKTHROUGH_CONTEXT} · records go to `{E.WALKTHROUGH_OUT}`")
        if not ok:
            st.caption(f":orange[DeBERTa not loaded: {off_reason}]")
        if st.button("Start", type="primary", icon=":material/play_arrow:", disabled=not consent, width="stretch"):
            ss.wt = {"pid": pid, "i": 0, "rows": [], "detail": [], "started": None, "results": {}}
            st.rerun()
    st.stop()

# --------------------------------------------------------------------------- finished
tasks = plan[wt["pid"]]
if wt["i"] >= len(tasks):
    path = E.save_walkthrough(wt["pid"], wt["rows"], wt["detail"], wt.get("verifier", ""))
    html_block('<div class="cc-welcome"><h2>Thank you!</h2><p>All answers are done. Please hand the laptop back.</p></div>')
    with st.expander("Facilitator: records", icon=":material/table:"):
        df = pd.DataFrame(wt["rows"], columns=E.RECORD_FIELDS)
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption(f"Saved to `{path}` and `{path.with_name(wt['pid'] + '_statements.jsonl')}`.")
        st.download_button("Download records CSV", df.to_csv(index=False), f"{wt['pid']}_records.csv",
                           icon=":material/download:")
        if st.button("Next participant", icon=":material/person_add:"):
            del ss.wt
            st.rerun()
    st.stop()

# --------------------------------------------------------------------------- one answer
task = {**tasks[wt["i"]], "participant_id": wt["pid"]}
aid = task["answer_id"]
ex = answers[aid]
with_ai = task["condition"] == E.WITH_AI
if aid not in wt["results"]:
    with st.spinner("Loading ..."):
        wt["results"][aid] = verify(ex)
    wt["verifier"] = wt["results"][aid].verifier
res: E.Result = wt["results"][aid]
if wt["started"] is None:
    wt["started"] = time.time()

head = st.columns([3, 1], vertical_alignment="center")
head[0].html(f'<div class="cc-kicker">Answer {wt["i"] + 1} of {len(tasks)}</div>'
             f'<div class="cc-claimtext" style="margin:.1rem 0 0">{esc(ex.question)}</div>')
st.progress(wt["i"] / len(tasks))
html_block('<div class="cc-note">' + (
    "Each statement shows <b>ClaimCheck's result</b>. It can be wrong: check the source and make your own call."
    if with_ai else "Check each statement against the source.") +
    " Mark it <b>Wrong</b> if the source does not support it.</div>")
st.write("")

left, right = st.columns([1.1, 1], gap="medium")
keys = [f"wt-{wt['pid']}-{aid}-{c.index}" for c in res.claims]
with left:
    for c, k in zip(res.claims, keys):
        with st.container(border=True, key=f"card-wt-{aid}-{c.index}"):
            html_block(f'<div class="cc-kicker">Statement {c.index + 1}</div>'
                       f'<div class="cc-claimtext" style="font-size:1.02rem;margin:.15rem 0 .4rem">{esc(c.text)}</div>')
            if with_ai:
                quote = f' <span style="color:var(--cc-muted);font-size:.86rem">· line {c.evidence[0] + 1}</span>' \
                    if c.evidence else ""
                html_block(badge(c.label) + quote +
                           f'<div class="cc-why cc-why-{c.label}" style="margin-top:.4rem">{esc(E.plain_reason(c))}</div>')
            st.segmented_control("Your judgment", E.JUDGE, key=k, label_visibility="collapsed")
    note = st.text_input("Anything to add? (optional)", key=f"wt-note-{wt['pid']}-{aid}")

    def submit() -> None:
        judged = [ss.get(k) for k in keys]
        if None in judged:
            st.toast("Mark every statement first.", icon=":material/warning:")
            return
        row, detail = E.walkthrough_record(task, res, judged, time.time() - wt["started"], note)
        wt["rows"].append(row)
        wt["detail"] += detail
        wt["i"] += 1
        wt["started"] = None

    missing = sum(ss.get(k) is None for k in keys)
    st.button("Submit and continue" if not missing else f"Mark {missing} more statement{'s' if missing != 1 else ''}",
              type="primary", icon=":material/send:", on_click=submit, disabled=bool(missing), width="stretch")

with right, st.container(border=True, key="card-wt-source"):
    st.markdown("**Source**")
    query = st.text_input("Search", key=f"wt-q-{aid}", placeholder="Search the source, e.g. 2025 or net income",
                          label_visibility="collapsed", icon=":material/search:")
    hl = sorted({c.evidence[0] for c in res.claims if c.evidence}) if with_ai else []
    with st.container(height=620, border=False):
        html_block(passage_html(res.lines, hl, None, query))
