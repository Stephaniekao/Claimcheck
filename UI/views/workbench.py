"""Review workbench: the page for the team and the user test. Choose a dataset
example or paste text, choose the verifier, switch between "With labels" and
"Source only" (Section 2 user test), show the reference labels, and review each
claim. The stakeholder page is assistant.py."""
from __future__ import annotations

import json
import time
import uuid

import streamlit as st

from claimcheck_ui import engine as E
from claimcheck_ui.look import (LABEL_COLOR, LABEL_ICON, badge, deberta, esc, html_block, inserted, md, meter,
                                passage_html, ragbench, style)

style()
ss = st.session_state
ss.setdefault("session", uuid.uuid4().hex[:12])
ss.setdefault("reviewed", set())


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### :material/rule: Review workbench")
    st.caption("For the team and the user test: datasets, verifiers, review modes and reference labels.")

    source = st.radio("Answer to check", ["Inserted Error Set v2", "RAGBench (validation)", "Paste your own"])
    ex: E.Example | None = None
    if source == "Inserted Error Set v2":
        items = inserted()
        by_id = {x.id: x for x in items}
        default = list(by_id).index("SB-CPB-01") if "SB-CPB-01" in by_id else 0
        pick = st.selectbox("Claim", list(by_id), index=default,
                            format_func=lambda i: f"{i} · {by_id[i].source.split('(')[1][:-1]}")
        ex = by_id[pick]
    elif source == "RAGBench (validation)":
        if not E.ragbench_available():
            st.warning("RAGBench is not downloaded. Run `python Baseline/fetch_ragbench.py` first.")
        else:
            subset = st.segmented_control("Subset", list(E.RAG_SUBSETS), default="FinQA") or "FinQA"
            items = ragbench(subset)
            only_bad = st.toggle("Only answers with an error", help="Uses the dataset's reference labels, so it is "
                                 "for demos. Leave it off for user testing.")
            if only_bad:
                items = [x for x in items if E.UNSUPPORTED in x.reference.values()]
            by_id = {x.id: x for x in items}
            pick = st.selectbox(f"Answer ({len(items):,})", list(by_id), format_func=lambda i: by_id[i].question[:70])
            ex = by_id[pick]

    st.divider()
    ok, why = E.deberta_status()
    verifier = st.radio("Verifier", ["Rule-based baseline", "DeBERTa-v3-large (release candidate)"],
                        captions=["Runs on a CPU. Explains each label with a named rule.",
                                  why if not ok else f"Calibrated probability · {why}"])
    if verifier.startswith("DeBERTa") and not ok:
        st.warning(f"DeBERTa is not available here: {why}. Using the baseline.")
        verifier = "Rule-based baseline"

    mode_name = st.segmented_control("Review mode", ["With labels", "Source only"],
                                     default="With labels",
                                     help="'Source only' hides every AI label, score and highlight: the "
                                          "comparison condition for user testing (Section 2).") or "With labels"
    mode = "labels" if mode_name == "With labels" else "source_only"
    show_ref = mode == "labels" and st.toggle("Show reference labels", help="Gold labels from the dataset, for demos "
                                              "and checking. Never shown in user testing.")
    st.divider()
    st.caption(f"Session `{ss.session}` · UI {E.UI_VERSION} · splitter {E.SPLITTER_VERSION}")


# --------------------------------------------------------------------------- page
tab_check, tab_log, tab_about = st.tabs([":material/rule: Check an answer", ":material/history: Feedback log",
                                         ":material/info: About"])

with tab_check:
    if source == "Paste your own":
        with st.container(border=True, key="card-input"):
            with st.form("custom_form", border=False):
                q = st.text_input("Question (optional)")
                a = st.text_area("AI answer", height=110,
                                 placeholder="Campbell's total revenue in fiscal 2024 was $5.26 billion.")
                p = st.text_area("Cited passage (one line or sentence per line)", height=150,
                                 placeholder="Meals & Beverages segment revenue for fiscal 2024: $5,258 million.\n"
                                             "Total revenues for fiscal 2024: $9,636 million.")
                if st.form_submit_button("Check claims", type="primary", icon=":material/play_arrow:"):
                    missing = E.missing_input(a, p)
                    if missing:
                        st.warning(missing)
                    else:
                        ss.custom_example = E.custom_example(a, p, q)
        ex = ss.get("custom_example")

    if ex is None:
        st.info("Choose an answer in the sidebar, or paste one above and press **Check claims**.")
        st.stop()

    use_deberta = verifier.startswith("DeBERTa")
    key = (ex.id, use_deberta, ex.answer, tuple(ex.passage))
    if ss.get("result_key") != key:
        with st.spinner("Checking claims ..."):
            res = deberta().verify(ex) if use_deberta else E.verify_baseline(ex)
        ss.update(result_key=key, result=res, shown_at=time.time())
    res: E.Result = ss.result
    rid = f"{abs(hash(key)):x}"
    labels = mode == "labels"
    n = len(res.claims)
    if n == 0:
        st.warning("The answer has no sentences to check.")
        st.stop()

    # ---- header
    html_block(f'<div class="cc-kicker">{esc(ex.source)}'
               f'{" · " + esc(ex.id) if not ex.id.startswith("custom") else ""}</div>')
    if ex.question:
        st.markdown(f"### {md(ex.question)}")
    if labels:
        html_block('<div class="cc-note"><b>Supported</b> means <i>supported by the cited source</i>, not verified as '
                   'true. Check the evidence and make the final call yourself.</div>')
    st.write("")

    # ---- which claim is selected
    sel_key, filt_key = f"sel-{rid}", f"filter-{rid}"
    view = ss.get(filt_key) or "All"
    visible = [c.index for c in res.claims if view != "Needs review" or c.label != E.SUPPORTED] \
        or [c.index for c in res.claims]
    if sel_key not in ss:
        first = [c.index for c in res.claims if c.label != E.SUPPORTED] if labels else []
        ss[sel_key] = (first or visible)[0]
    if ss[sel_key] is None or ss[sel_key] not in visible:  # a pill was clicked off, or the filter hid it
        ss[sel_key] = ss.get(f"last-{rid}") if ss.get(f"last-{rid}") in visible else visible[0]
    selected = ss[sel_key]
    ss[f"last-{rid}"] = selected

    # ---- answer card
    with st.container(border=True, key="card-answer"):
        parts, pos = [], 0
        for cl in res.claims:
            parts.append(esc(ex.answer[pos:cl.start]))
            cls = (f"cc-{cl.label}" if labels else "cc-plain") + (" cc-sel" if cl.index == selected else "")
            parts.append(f'<span class="cc-claim {cls}">{esc(ex.answer[cl.start:cl.end])}<sup>{cl.index + 1}</sup></span>')
            pos = cl.end
        parts.append(esc(ex.answer[pos:]))
        html_block('<div class="cc-kicker" style="margin-bottom:.3rem">AI answer</div>'
                   f'<div class="cc-answer">{"".join(parts).replace(chr(10), "<br>")}</div>')

        done = sum((rid, cl.index) in ss.reviewed for cl in res.claims)
        if labels:
            counts = {lab: sum(cl.label == lab for cl in res.claims) for lab in LABEL_COLOR}
            bar = "".join(f'<span style="width:{v / n * 100:.2f}%;background:{LABEL_COLOR[k]}"></span>'
                          for k, v in counts.items() if v)
            legend = "".join(f'<span><span class="cc-dot" style="background:{LABEL_COLOR[k]}"></span>{k} <b>{v}</b></span>'
                             for k, v in counts.items())
            html_block(f'<div class="cc-dist">{bar}</div><div class="cc-legend">{legend}'
                       f'<span>· Needs review <b>{len(res.needs_review())}</b> of {n}</span>'
                       f'<span>· {esc(res.verifier)}, {res.ms_per_claim:.1f} ms per claim</span></div>')
        if labels and not res.needs_review():
            html_block(f'<div class="cc-note">{esc(E.OMISSION_NOTE)}</div>')
            st.write("")
        bar_col, dl_col = st.columns([4, 1.3], vertical_alignment="bottom")
        bar_col.progress(done / n, text=f"Reviewed {done} of {n} claim{'s' if n != 1 else ''}")
        if labels:
            dl_col.download_button("Record of this check", json.dumps(E.verification_record(ex, res), indent=2,
                                   ensure_ascii=False), file_name=f"claimcheck_{ex.id}.json", mime="application/json",
                                   icon=":material/download:", width="stretch",
                                   help="Claims, labels, reasons, evidence and verifier versions (for compliance).")

    # ---- claim navigator
    def label_for(i: int) -> str:
        mark = " ✓" if (rid, i) in ss.reviewed else ""
        return f"{LABEL_ICON[res.claims[i].label]} {i + 1}{mark}" if labels else f"Claim {i + 1}{mark}"

    def step(delta: int) -> None:
        cur = ss[sel_key] if ss.get(sel_key) in visible else visible[0]
        ss[sel_key] = visible[(visible.index(cur) + delta) % len(visible)]

    nav = st.columns([5, 2.2, 1, 1], vertical_alignment="bottom")
    with nav[0]:
        st.pills("Claims", visible, format_func=label_for, key=sel_key)
    if labels:
        nav[1].segmented_control("Show", ["All", "Needs review"], default="All", key=filt_key)
    nav[2].button("Prev", icon=":material/chevron_left:", on_click=step, args=(-1,), width="stretch")
    nav[3].button("Next", icon=":material/chevron_right:", on_click=step, args=(1,), width="stretch")
    c = res.claims[selected]

    # ---- claim and evidence side by side
    left, right = st.columns([1.05, 1], gap="medium")
    with left, st.container(border=True, key="card-claim"):
        html_block(f'<div class="cc-kicker">Claim {c.index + 1} of {n}</div>'
                   f'<div class="cc-claimtext">{esc(c.text)}</div>')
        if labels:
            ref = ""
            if show_ref:
                note = f" · {esc(ex.note)}" if ex.context == "inserted" and ex.note else ""
                ref = (f'<span class="cc-ref">reference: {esc(c.reference)}{note}</span>' if c.reference
                       else '<span class="cc-ref">reference: none (split differs from the dataset)</span>')
            html_block(badge(c.label) + ref + meter(c.score, res.thresholds, c.label))
            band = ("Ticks at ⅓ and ⅔: below is Unsupported, between is Uncertain, above is Supported."
                    if len(res.thresholds) == 2 else f"Tick at the threshold {res.thresholds[0]:.2f}.")
            st.caption(f"{res.score_name}. {band}")
            st.markdown(f"**In plain words.** {md(E.plain_reason(c))}")
            st.markdown(f"**Details.** {md(c.explanation)}")
            if c.rule:
                st.caption(f"Rule: {E.RULE_TEXT.get(c.rule, c.rule)} · `{c.rule}`")

            if not use_deberta:
                with st.expander("What if the claim said something else?", icon=":material/science:"):
                    st.caption("Edit the claim and the baseline re-checks it against the same passage, instantly. "
                               "Try changing the number, the year, or *total* to *segment*.")
                    edited = st.text_input("Edited claim", value=c.text, key=f"wi-{rid}-{c.index}",
                                           label_visibility="collapsed")
                    if edited.strip() and edited.strip() != c.text:
                        w = E.what_if_baseline(ex, edited.strip())
                        change = ("Label unchanged" if w.label == c.label
                                  else f"Label changed: {c.label} → <b>{w.label}</b>")
                        html_block(f'<div class="cc-whatif">{badge(w.label)} &nbsp; score <b>{w.score:.2f}</b> · '
                                   f'{change}<br><span style="color:var(--cc-muted)">{esc(w.explanation)}</span></div>')

        st.divider()
        html_block('<div class="cc-kicker">Your review</div>')
        jk, bk, tk = f"j-{rid}-{c.index}", f"b-{rid}-{c.index}", f"t-{rid}-{c.index}"
        st.segmented_control("Is this claim supported by the cited passage?", E.JUDGMENTS, key=jk)
        st.multiselect("Better evidence (optional)", range(len(res.lines)), key=bk,
                       format_func=lambda i: f"{i + 1}. {res.lines[i][:90]}", placeholder="Pick passage lines")
        st.text_area("Why? (optional)", height=68, key=tk, placeholder="e.g. the passage gives the segment, not the total")

        def save(claim: E.ClaimResult = c) -> None:
            if ss.get(jk) is None:
                st.toast("Choose an answer first.", icon=":material/warning:")
                return
            E.save_feedback(E.feedback_record(ss.session, ex, res, claim, mode, ss[jk], list(ss.get(bk) or []),
                                              ss.get(tk) or "", time.time() - ss.shown_at))
            ss.reviewed.add((rid, claim.index))
            st.toast("Review saved. It is checked against the filing before it changes anything.",
                     icon=":material/check:")
            todo = [i for i in visible if (rid, i) not in ss.reviewed]
            if todo:
                ss[sel_key] = todo[0]

        st.button("Save review and go to the next claim", type="primary", icon=":material/send:", on_click=save,
                  width="stretch")

    with right, st.container(border=True, key="card-evidence"):
        top = st.columns([1, 1.25], vertical_alignment="center")
        top[0].markdown("**Cited passage**")
        pview = "Full text"
        if labels and c.evidence:
            pview = top[1].segmented_control("View", ["Evidence", "Full text"], default="Evidence",
                                             key=f"pv-{rid}-{c.index}", label_visibility="collapsed") or "Evidence"
        query = st.text_input("Search the passage", key=f"q-{rid}", placeholder="Search the passage, e.g. 2024 or total",
                              label_visibility="collapsed", icon=":material/search:")
        hl = c.evidence if labels else []
        only = c.evidence if pview == "Evidence" and not query.strip() else None
        if only is None:
            with st.container(height=430, border=False):
                html_block(passage_html(res.lines, hl, None, query))
        else:
            html_block(passage_html(res.lines, hl, only))
        if labels:
            st.caption("Dark: the line that decided the label. Light: other lines the verifier compared."
                       if c.evidence else "No passage line matched this claim, so nothing is highlighted.")

# --------------------------------------------------------------------------- feedback log
with tab_log:
    log = E.load_feedback()
    if log.empty:
        st.info(f"No reviews yet. They are saved to `{E.FEEDBACK_FILE}`.")
    else:
        mine = st.toggle("This session only", value=True)
        view_log = log[log.session == ss.session] if mine else log
        m = st.columns(4)
        m[0].metric("Reviews", len(view_log))
        rated = view_log.dropna(subset=["agrees_with_label"]) if "agrees_with_label" in view_log else view_log.iloc[0:0]
        m[1].metric("Agreed with the label", f"{rated.agrees_with_label.astype(bool).mean():.0%}" if len(rated) else "–")
        refd = view_log.dropna(subset=["reference_label"]) if "reference_label" in view_log else view_log.iloc[0:0]
        refd = refd[refd.user_judgment.isin([E.SUPPORTED, E.UNSUPPORTED])]
        m[2].metric("Matched the reference label", f"{(refd.user_judgment == refd.reference_label).mean():.0%}"
                    if len(refd) else "–")
        m[3].metric("Median seconds per review", f"{view_log.seconds_on_page.median():.0f}" if len(view_log) else "–")
        cols = ["saved_at_utc", "review_mode", "example_id", "claim_index", "verifier", "label", "user_judgment",
                "agrees_with_label", "reference_label", "seconds_on_page", "comment"]
        st.dataframe(view_log[[col for col in cols if col in view_log]], hide_index=True, width="stretch")
        st.download_button("Download as JSONL", E.FEEDBACK_FILE.read_bytes(), "claimcheck_feedback.jsonl",
                           icon=":material/download:")

with tab_about:
    st.markdown(f"""
**What ClaimCheck does.** It splits an AI answer into claims (one per sentence), checks each claim against the
cited passage, and labels it **Supported**, **Unsupported** or **Uncertain**, with a reason and the evidence.
The person reviewing the answer makes the final decision.

**What the labels mean.** *Supported* means the cited passage supports the claim, not that the claim is true.
*Unsupported* can also mean the citation is wrong or incomplete. *Uncertain* means there is not enough evidence
to decide, so a person should check.

**Verifiers.**
- *Rule-based baseline:* normalizes numbers (units, scale, rounding, sign), matches the line item, then applies
  named rules in a fixed order. Its score ranks claims but is not a calibrated probability.
- *DeBERTa-v3-large, seed {E.DEBERTA_SEED} (release candidate, `RELEASE_PLAN.md`):* gives a calibrated probability that the
  passage supports the claim, with its own saved temperature and thresholds. It needs the checkpoint folder,
  which is stored outside git.

**Known limits.** On RAGBench the baseline marks most claims Uncertain, because calculated values are not
checked; DeBERTa's flags on RAGBench are right only 9–17% of the time. Always read the evidence.

**Feedback.** Reviews are stored with a random session id and no personal details. They never change a label
directly: feedback is checked against the original filing first.
""")
