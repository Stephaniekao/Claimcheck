"""Shared look for both pages: the CSS, small HTML helpers and cached loaders.
The theme colours themselves are in UI/.streamlit/config.toml."""
from __future__ import annotations

import html
import re

import streamlit as st

from . import engine as E

CSS = """
<style>
:root {
  --cc-navy: #1D2B4F; --cc-teal: #2E7D7A; --cc-card: #FFFFFF; --cc-muted: #6B7280;
  --cc-sup: #1F8A5B; --cc-sup-bg: #E3F2EA; --cc-uns: #C0392B; --cc-uns-bg: #FBE7E4;
  --cc-unc: #B7791F; --cc-unc-bg: #FBF0DA; --cc-ev: #D5E9E7; --cc-ev2: #EEF5F4;
}
.block-container { padding-top: 2.2rem; max-width: 1380px; }
[class*="st-key-card"] { background: var(--cc-card); box-shadow: 0 1px 3px rgba(29,43,79,.07); }
.cc-kicker { font-size: .74rem; letter-spacing: .09em; text-transform: uppercase; color: var(--cc-teal); font-weight: 700; }
.cc-note { border-left: 3px solid var(--cc-teal); background: var(--cc-ev2); padding: .55rem .8rem; border-radius: 6px;
           font-size: .9rem; }
.cc-answer { line-height: 2.05; font-size: 1.04rem; }
.cc-claim { padding: 3px 5px; border-radius: 6px; }
.cc-claim sup { font-size: .68rem; font-weight: 700; margin-left: 3px; opacity: .8; }
.cc-claim.cc-sel { box-shadow: 0 0 0 2px var(--cc-teal); }
.cc-plain { background: #F1EEE6; }
.cc-Supported { background: var(--cc-sup-bg); } .cc-Unsupported { background: var(--cc-uns-bg); }
.cc-Uncertain { background: var(--cc-unc-bg); }
.cc-badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 999px;
            font-weight: 600; font-size: .86rem; }
.cc-badge::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
.cc-badge.cc-Supported { color: var(--cc-sup); } .cc-badge.cc-Unsupported { color: var(--cc-uns); }
.cc-badge.cc-Uncertain { color: var(--cc-unc); }
.cc-ref { display: inline-block; margin-left: 8px; padding: 3px 10px; border-radius: 999px; font-size: .8rem;
          border: 1px dashed var(--cc-muted); color: var(--cc-muted); }
.cc-claimtext { font-size: 1.12rem; font-weight: 500; line-height: 1.55; margin: .25rem 0 .7rem; }
.cc-dist { display: flex; height: 10px; border-radius: 999px; overflow: hidden; background: #EEE; margin: .6rem 0 .5rem; }
.cc-dist span { display: block; height: 100%; }
.cc-legend { display: flex; gap: 16px; flex-wrap: wrap; font-size: .86rem; color: var(--cc-muted); margin-bottom: .4rem; }
.cc-legend b { color: var(--cc-navy); }
.cc-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }
.cc-meter { position: relative; height: 12px; border-radius: 999px; background: #EFECE4; margin: .9rem 0 .25rem; }
.cc-fill { height: 100%; border-radius: 999px; }
.cc-fill-Supported { background: var(--cc-sup); } .cc-fill-Unsupported { background: var(--cc-uns); }
.cc-fill-Uncertain { background: var(--cc-unc); }
.cc-tick { position: absolute; top: -4px; width: 2px; height: 20px; background: var(--cc-navy); opacity: .55; }
.cc-meter-cap { display: flex; justify-content: space-between; font-size: .78rem; color: var(--cc-muted); }
.cc-passage { font-size: .92rem; line-height: 1.55; }
.cc-line { padding: 5px 10px; border-left: 3px solid transparent; border-radius: 4px; margin: 2px 0; }
.cc-ev1 { background: var(--cc-ev); border-left-color: var(--cc-teal); }
.cc-ev2 { background: var(--cc-ev2); border-left-color: rgba(46,125,122,.45); }
.cc-num { color: var(--cc-muted); font-size: .74rem; margin-right: 8px; font-variant-numeric: tabular-nums; }
.cc-passage mark { background: #FFE58F; padding: 0 2px; border-radius: 3px; }
.cc-whatif { margin-top: .4rem; padding: .6rem .8rem; border-radius: 8px; background: #F7F5F0; font-size: .9rem; }

/* stakeholder view */
.cc-hero h1 { font-family: Poppins, sans-serif; font-weight: 800; font-size: 2.3rem; margin: 0 0 .2rem; color: var(--cc-navy); }
.cc-hero p { color: var(--cc-muted); font-size: 1.02rem; margin: 0; }
.cc-steps { display: flex; gap: 10px; flex-wrap: wrap; margin: 1rem 0 .4rem; }
.cc-step { display: flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px; background: #FFF;
           border: 1px solid #E4E0D6; font-size: .86rem; color: var(--cc-navy); }
.cc-step b { display: inline-grid; place-items: center; width: 20px; height: 20px; border-radius: 50%;
             background: var(--cc-teal); color: #FFF; font-size: .72rem; }
.cc-verdict { display: flex; gap: 14px; align-items: flex-start; padding: 1rem 1.1rem; border-radius: 12px; }
.cc-verdict .cc-vicon { font-size: 1.7rem; line-height: 1; }
.cc-verdict h3 { margin: 0 0 .2rem; font-size: 1.2rem; font-family: Poppins, sans-serif; }
.cc-verdict p { margin: 0; font-size: .92rem; }
.cc-v-ok { background: var(--cc-sup-bg); color: #145C3C; } .cc-v-warn { background: var(--cc-uns-bg); color: #7F2318; }
.cc-stmt { display: flex; gap: 12px; align-items: flex-start; }
.cc-stmt .cc-icon { flex: none; display: grid; place-items: center; width: 30px; height: 30px; border-radius: 50%;
                    color: #FFF; font-weight: 700; font-size: .95rem; }
.cc-icon.cc-i-Supported { background: var(--cc-sup); } .cc-icon.cc-i-Unsupported { background: var(--cc-uns); }
.cc-icon.cc-i-Uncertain { background: var(--cc-unc); }
.cc-status { font-weight: 700; font-size: .92rem; }
.cc-status.cc-s-Supported { color: var(--cc-sup); } .cc-status.cc-s-Unsupported { color: var(--cc-uns); }
.cc-status.cc-s-Uncertain { color: var(--cc-unc); }
.cc-stext { font-size: 1.02rem; line-height: 1.5; margin: .15rem 0 .25rem; }
.cc-plainwhy { color: #374151; font-size: .93rem; }
.cc-quote { margin: .5rem 0 0; padding: .55rem .8rem; border-left: 3px solid var(--cc-teal); background: var(--cc-ev2);
            border-radius: 6px; font-size: .9rem; }
.cc-quote small { display: block; color: var(--cc-muted); font-size: .74rem; margin-bottom: 2px; text-transform: uppercase;
                  letter-spacing: .06em; }
.cc-footnote { color: var(--cc-muted); font-size: .82rem; line-height: 1.5; }
</style>
"""


def style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


LABEL_COLOR = {E.SUPPORTED: "var(--cc-sup)", E.UNSUPPORTED: "var(--cc-uns)", E.UNCERTAIN: "var(--cc-unc)"}
LABEL_ICON = {E.SUPPORTED: ":material/check_circle:", E.UNSUPPORTED: ":material/cancel:", E.UNCERTAIN: ":material/help:"}


@st.cache_resource(show_spinner="Loading the Inserted Error Set ...")
def inserted() -> list[E.Example]:
    return E.inserted_examples()


@st.cache_resource(show_spinner="Loading RAGBench validation answers ...")
def ragbench(subset: str) -> list[E.Example]:
    return E.ragbench_examples(subset)


@st.cache_resource(show_spinner="Loading DeBERTa (about 1.7 GB) ...")
def deberta() -> E.DebertaVerifier:
    return E.DebertaVerifier()


def esc(text: str) -> str:
    """For HTML blocks. '$' becomes an entity so Streamlit does not read "$5 ... $9" as LaTeX."""
    return html.escape(text).replace("$", "&#36;")


MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+|~$])")


def md(text: str) -> str:
    """For plain Markdown: backslash-escape Markdown and LaTeX characters."""
    return MD_SPECIAL.sub(r"\\\1", text)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def badge(label: str) -> str:
    return f'<span class="cc-badge cc-{label}">{esc(E.LABEL_TEXT[label])}</span>'


def meter(score: float, thresholds: list[float], label: str) -> str:
    ticks = "".join(f'<span class="cc-tick" style="left:{t * 100:.1f}%"></span>' for t in thresholds)
    return (f'<div class="cc-meter"><div class="cc-fill cc-fill-{label}" style="width:{max(score, .015) * 100:.1f}%">'
            f'</div>{ticks}</div><div class="cc-meter-cap"><span>0</span><span><b>{score:.2f}</b></span><span>1</span></div>')


def passage_html(lines: list[str], highlight: list[int], only: list[int] | None = None, query: str = "") -> str:
    rows = []
    pat = re.compile(re.escape(esc(query.strip())), re.I) if query.strip() else None
    for i, line in enumerate(lines):
        if only is not None and i not in only:
            continue
        text = esc(line)
        if pat:
            if not pat.search(text):
                continue
            text = pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", text)
        cls = "cc-ev1" if highlight and i == highlight[0] else "cc-ev2" if i in highlight else ""
        rows.append(f'<div class="cc-line {cls}"><span class="cc-num">{i + 1}</span>{text}</div>')
    if not rows:
        return '<div class="cc-passage" style="color:var(--cc-muted)">No line matches.</div>'
    return f'<div class="cc-passage">{"".join(rows)}</div>'
