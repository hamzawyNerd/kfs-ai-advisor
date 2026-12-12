"""مرشد أكاديمي لطلبة كلية الذكاء الاصطناعي، مبني على لوائح الكلية.

Streamlit app: Arabic-first, right-to-left, and every answer quotes the article
it came from with the document and page so a student can check it.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from rag.answer import compose
from rag.retrieve import Retriever

BASE = Path(__file__).resolve().parent
INDEX = BASE / "data" / "index"

st.set_page_config(page_title="مرشد كلية الذكاء الاصطناعي", page_icon="🎓", layout="wide")

st.markdown(
    """
    <style>
      .stApp, .stMarkdown, .stChatInput textarea { direction: rtl; text-align: right; }
      .cite { border-right: 4px solid #2e7d32; background: #f6f8f6; padding: .7rem .9rem;
              margin: .5rem 0; border-radius: 6px; direction: rtl; text-align: right; }
      .cite .head { font-weight: 700; font-size: .95rem; color: #1b5e20; }
      .cite .quote { margin-top: .35rem; line-height: 1.9; }
      .cite .meta { font-size: .8rem; color: #555; margin-top: .3rem; }
      .note { background: #fff8e1; border-right: 4px solid #f9a825; padding: .5rem .8rem;
              border-radius: 6px; margin: .4rem 0; direction: rtl; }
      .refuse { background: #fdecea; border-right: 4px solid #c62828; padding: .6rem .9rem;
                border-radius: 6px; direction: rtl; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="بحمّل اللوائح…")
def load_retriever():
    retriever = Retriever(INDEX, use_dense=True, use_rerank=False)
    articles = json.loads((INDEX / "articles.json").read_text(encoding="utf-8"))
    meta = {c["id"]: c for c in retriever.config.get("corpora", [])}
    return retriever, articles, meta, retriever.config


retriever, articles, META, CONFIG = load_retriever()


with st.sidebar:
    st.markdown("### المرشد الأكاديمي")
    st.caption("بجاوب من نصوص اللوائح بس، وبقول لك اسم اللائحة والمادة والصفحة.")

    level = st.radio("المرحلة", ["بكالوريوس", "دراسات عليا", "الكل"], index=0)
    pool = [c for c in CONFIG["corpora"]
            if level == "الكل" or (level == "بكالوريوس") == (c["level"] == "undergraduate")]
    labels = {c["id"]: f"{c['short']} ({c['year'] or '—'})" for c in pool}
    chosen = st.multiselect("اللوائح", list(labels), default=list(labels),
                            format_func=lambda k: labels[k])
    mode = st.radio("طريقة البحث", ["hybrid", "bm25"], index=0,
                    help="hybrid = بحث بالكلمات + بحث بالمعنى، bm25 = بالكلمات فقط")
    show_full = st.checkbox("أظهر نص المادة كامل", value=False)

    st.divider()
    docs = CONFIG.get("documents", [])
    st.caption(f"{CONFIG.get('n_chunks', 0)} مقطع من {len(CONFIG.get('corpora', []))} لوائح")
    for d in docs:
        st.caption(f"• {META[d['id']]['short']}: {d['articles']} مادة" +
                   (" — فيه صفحات ممسوحة" if d.get("scanned_pages") else ""))

st.title("مرشد طلبة كلية الذكاء الاصطناعي — جامعة كفر الشيخ")
st.caption("اسأل عن الساعات المعتمدة، الغياب، الإنذار، التقديرات، القيد، أو مقررات أي مستوى. "
           "كل إجابة معاها نص المادة ورقم الصفحة.")

SAMPLES = [
    "كام ساعة معتمدة محتاج عشان أتخرج؟",
    "أقصى عدد ساعات أقدر أسجلها في الفصل؟",
    "لو معدلي التراكمي أقل من 2 إيه اللي يحصل؟",
    "نسبة الحضور المطلوبة لدخول الامتحان؟",
    "إيه شروط القيد في الماجستير؟",
    "إيه المقررات في الفرقة الثالثة؟",
]

if "history" not in st.session_state:
    st.session_state.history = []
if "pending" not in st.session_state:
    st.session_state.pending = None


def render(payload: dict) -> None:
    if payload.get("refused"):
        st.markdown(f'<div class="refuse">{payload["answer"]}</div>', unsafe_allow_html=True)
        return
    st.markdown(payload["answer"])
    for c in payload["citations"]:
        head = f"{c['document']} — {c['label']}"
        page = f"صفحة {c['page']}" if c.get("page") else ""
        ocr = " • نص مستخرج من صفحة ممسوحة" if c.get("ocr") else ""
        link = f' • <a href="{c["url"]}#page={c["page"]}" target="_blank">افتح اللائحة</a>' if c.get("url") else ""
        st.markdown(
            f'<div class="cite"><div class="head">{head}</div>'
            f'<div class="quote">«{c["quote"]}»</div>'
            f'<div class="meta">{page}{ocr}{link}</div></div>',
            unsafe_allow_html=True,
        )
    for note in payload.get("notes", []):
        st.markdown(f'<div class="note">{note}</div>', unsafe_allow_html=True)
    st.caption("الإجابة دي اقتباس حرفي من النص اللي فوق، ومفيش تأليف. لو النص مش بيجاوب على سؤالك، "
               "يبقى اللائحة غالبًا مش بتغطيه — جرّب تصيغ السؤال تاني أو تغيّر اللائحة من القائمة.")
    if show_full and payload["citations"]:
        c = payload["citations"][0]
        full = articles.get(c["corpus"], {}).get(str(c["article"]), "")
        if full:
            with st.expander("نص المادة كامل"):
                st.write(full)


for role, payload in st.session_state.history:
    with st.chat_message("user" if role == "user" else "assistant"):
        if role == "user":
            st.markdown(payload)
        else:
            render(payload)

if not st.session_state.history:
    cols = st.columns(3)
    for i, q in enumerate(SAMPLES):
        if cols[i % 3].button(q, use_container_width=True):
            st.session_state.pending = q

question = st.chat_input("اكتب سؤالك…")
if question:
    st.session_state.pending = question

if st.session_state.pending:
    q = st.session_state.pending
    st.session_state.pending = None
    st.session_state.history.append(("user", q))
    with st.chat_message("user"):
        st.markdown(q)
    prefer = [c["id"] for c in pool if c["authority"] == "primary" and c["id"] in chosen]
    results = retriever.search(q, k=6, mode=mode, corpora=chosen or None, prefer=prefer or None)
    payload = compose(q, results, META, articles=articles)
    st.session_state.history.append(("assistant", payload))
    with st.chat_message("assistant"):
        render(payload)
