"""
app.py - Prototipe Pencarian Semantik (Streamlit)
Tugas 3 Temu Kembali Informasi - Koleksi Kesehatan Kulit (Wikipedia Bahasa Indonesia)

Alur: query -> embedding (Sentence Transformers) -> cosine similarity ke embedding dokumen -> ranking -> Top-K
Pembanding: BM25, TF-IDF + cosine, dan Hybrid (BM25 + Semantic dengan Reciprocal Rank Fusion).

Jalankan:  streamlit run app.py
"""
import html as H
import json
import os
import re
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ir_core import BM25, TFIDF, preprocess, rrf_fuse, stem_word

BASE = Path(__file__).parent
DATA = BASE / "data" if (BASE / "data" / "dataset_crawling_ir.csv").exists() else BASE
OUT = BASE / "outputs" if (BASE / "outputs" / "run_info.json").exists() else BASE
EMB = OUT / "embeddings" if (OUT / "embeddings").exists() else BASE
MODEL_PATHS = json.loads(os.environ.get("T3_MODEL_PATHS", "{}"))
EXAMPLES = ["obat jerawat", "infeksi jamur pada kulit", "kudis tungau gatal", "kanker kulit karsinoma",
            "penyakit akibat gigitan serangga", "merawat kulit bayi yang baru lahir",
            "bagaimana tubuh mengeluarkan keringat", "kulit mengelupas parah akibat reaksi terhadap obat"]
METHODS = ["Semantic Search", "BM25", "TF-IDF + Cosine", "Hybrid (BM25 + Semantic)"]
REP_LABELS = {"Chunk terbaik (utama)": "max", "Awal dokumen (512 token)": "trunc"}

st.set_page_config(page_title="Pencarian Semantik - Kesehatan Kulit", page_icon="🧴", layout="wide", initial_sidebar_state="expanded")


# ----------------------------------------------------------------------------- sumber daya (di-cache)
@st.cache_resource(show_spinner="Menyiapkan koleksi dan indeks BM25 / TF-IDF ...")
def resources():
    df = pd.read_csv(DATA / "dataset_crawling_ir.csv").set_index("doc_id", drop=False)
    ids = list(df.index)
    pre = pd.read_csv(DATA / "dataset_preprocessed.csv")
    tok = dict(zip(pre["doc_id"], pre["tokens"].fillna("").str.split()))
    q = pd.read_csv(DATA / "queries.csv") if (DATA / "queries.csv").exists() else pd.DataFrame()
    gt = {str(r["query"]).strip().lower(): set(str(r["relevant_docs"]).split(";")) for _, r in q.iterrows()} if len(q) else {}
    run = json.loads((OUT / "run_info.json").read_text()) if (OUT / "run_info.json").exists() else {}
    models = sorted((p.name[:-10] for p in EMB.glob("*_meta.json") if "_cw" not in p.name), key=lambda k: (k != "e5-small", k))
    c0 = pd.read_csv(EMB / f"{models[0]}_chunks.csv") if models else pd.DataFrame(columns=["doc_id", "text"])
    return {"df": df, "ids": ids, "tok": tok, "bm": BM25(ids, [tok[d] for d in ids]), "tf": TFIDF(ids, [tok[d] for d in ids]),
            "gt": gt, "run": run, "models": models, "lex": {d: g["text"].tolist() for d, g in c0.groupby("doc_id")}}


R = resources()
DF, IDS, TOK, BM, TF, GT, RUN, MODELS, LEX = R["df"], R["ids"], R["tok"], R["bm"], R["tf"], R["gt"], R["run"], R["models"], R["lex"]
if not MODELS:
    st.error("File embedding (*_meta.json, *_chunks.npy, *_chunks.csv) tidak ditemukan. Pastikan semua file dari folder outputs/embeddings sudah di-upload ke GitHub.")
    st.stop()


@st.cache_resource(show_spinner="Memuat model embedding (pertama kali bisa beberapa menit) ...", max_entries=1)
def load_sem(key):
    from sentence_transformers import SentenceTransformer
    meta = json.loads((EMB / f"{key}_meta.json").read_text())
    e5 = "e5" in meta["model"].lower()
    model = SentenceTransformer(MODEL_PATHS.get(key, meta["model"]))
    model.max_seq_length = 512 if e5 else 128
    chunks = pd.read_csv(EMB / f"{key}_chunks.csv")
    pos = {d: i for i, d in enumerate(IDS)}
    cd = chunks["doc_id"].map(pos).to_numpy()
    S = {"key": key, "model": model, "name": meta["model"], "q_prefix": "query: " if e5 else "", "chunks": chunks,
         "E": np.load(EMB / f"{key}_chunks.npy"), "T": np.load(EMB / f"{key}_trunc.npy"),
         "slices": {i: np.where(cd == i)[0] for i in range(len(IDS))}}
    S["first"] = {IDS[i]: int(ix[0]) for i, ix in S["slices"].items()}
    return S


def sem_search(S, query, rep="max"):
    """query -> embedding -> cosine similarity -> skor dokumen. Mengembalikan (ranking, passage per dok, qvec, sims chunk)."""
    qv = S["model"].encode([S["q_prefix"] + query], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = S["E"] @ qv
    if rep == "trunc":
        sc = S["T"] @ qv
        best = {d: S["first"][d] for d in IDS}
    else:
        sc, best = np.empty(len(IDS)), {}
        for i, ix in S["slices"].items():
            j = ix[int(np.argmax(sims[ix]))]
            sc[i], best[IDS[i]] = sims[j], int(j)
    order = np.argsort(-sc)
    return [(IDS[i], float(sc[i])) for i in order], {d: S["chunks"].loc[j, "text"] for d, j in best.items()}, qv, sims


# ----------------------------------------------------------------------------- teks & kartu
def qstems(q):
    return set(preprocess(q))


def _hit(word, stems, raw):
    low = re.sub(r"[^a-z]", "", word.lower())
    return len(low) >= 3 and (low in raw or stem_word(low) in stems)


def highlight(text, query, n=58):
    stems, raw = qstems(query), set(re.findall(r"[a-z]{3,}", query.lower()))
    words = text.split()
    flags = [_hit(w, stems, raw) for w in words]
    start = 0
    if sum(flags) and len(words) > n:
        start = max(range(0, len(words) - n + 1), key=lambda s: (sum(flags[s:s + n]), -s))
    seg = zip(words[start:start + n], flags[start:start + n])
    out = " ".join(f"<mark>{H.escape(w)}</mark>" if f else H.escape(w) for w, f in seg)
    return ("… " if start > 0 else "") + out + (" …" if start + n < len(words) else "")


def lex_passage(d, query):
    stems, raw = qstems(query), set(re.findall(r"[a-z]{3,}", query.lower()))
    return max(LEX.get(d, [DF.loc[d, "content"]]), key=lambda t: sum(_hit(w, stems, raw) for w in t.split()))


def overlap_chip(d, query):
    q = qstems(query)
    hit = sorted(q & set(TOK[d]))
    if not q:
        return ""
    if hit:
        return f'<span class="pill ok">kata cocok {len(hit)}/{len(q)}: {H.escape(", ".join(hit))}</span>'
    return '<span class="pill vec">tanpa kata yang sama · ditemukan lewat kedekatan vektor</span>'


def cards(res, label, passages, query, show_gt, extra=None, compact=False):
    if not res:
        return '<div class="empty">Tidak ada dokumen yang cocok dengan query ini.<br>Coba kata kunci lain atau gunakan kalimat yang lebih lengkap.</div>'
    rel = GT.get(query.strip().lower()) if show_gt else None
    top = max(abs(s) for _, s in res) or 1.0
    out = []
    for r, (d, s) in enumerate(res, 1):
        row = DF.loc[d]
        gt = "" if rel is None else (' <span class="gt yes">✔ relevan</span>' if d in rel else ' <span class="gt no">✘ tidak relevan</span>')
        w = max(4, min(100, int(abs(s) / top * 100)))
        head = (f'<div class="head"><a class="title" href="{H.escape(row["url"])}" target="_blank" rel="noopener">{H.escape(row["title"])}</a>'
                f'<span class="did">{d}</span>{gt}</div>')
        bar = f'<div class="score"><span class="lbl">{label}</span><b>{s:.4f}</b><span class="bar"><i style="width:{w}%"></i></span></div>'
        if compact:
            out.append(f'<div class="card compact"><div class="rank">{r}</div><div class="body">{head}{bar}</div></div>')
            continue
        pas = passages.get(d) or lex_passage(d, query)
        ex = f'<span class="pill hy">{H.escape(extra[d])}</span>' if extra and d in extra else ""
        out.append(f'<div class="card"><div class="rank">{r}</div><div class="body">{head}{bar}'
                   f'<p class="passage">{highlight(pas, query)}</p><div class="why">{overlap_chip(d, query)}{ex}'
                   f'<span class="pill cat">{H.escape(str(row["source_seed"]).replace("_", " "))}</span></div></div></div>')
    return "".join(out)


def steps_html(query, S, rep, qv, sims, bm_all, rank, rrf_k, fused):
    toks = preprocess(query)
    top_rows = "".join(
        f'<li><b>{sims[j]:.4f}</b> · {H.escape(DF.loc[S["chunks"].loc[j, "doc_id"], "title"])} '
        f'<span class="muted">- {H.escape(S["chunks"].loc[j, "text"][:110])} …</span></li>' for j in np.argsort(-sims)[:3])
    d, s = fused[0]
    rb = next((i for i, (x, _) in enumerate(bm_all, 1) if x == d), None)
    rs = next((i for i, (x, _) in enumerate(rank, 1) if x == d), None)
    parts = " + ".join(f"1/({rrf_k}+{r})" for r in (rb, rs) if r)
    ex = (f'<p>Contoh dokumen peringkat 1 hybrid: <b>{H.escape(DF.loc[d, "title"])}</b> → peringkat BM25 = {rb or "-"}, '
          f'peringkat Semantic = {rs or "-"} → RRF = {parts} = <b>{s:.4f}</b></p>')
    vals = ", ".join(f"{v:.3f}" for v in qv[:8])
    step = lambda n, t, b: f'<div class="step"><div class="n">{n}</div><div><h4>{t}</h4>{b}</div></div>'
    return ('<div class="steps">'
            + step(1, "Query pengguna", f'<p class="q">“{H.escape(query)}”</p>')
            + step(2, "Embedding query (model yang sama dengan dokumen)",
                   f'<p>Model <code>{H.escape(S["name"])}</code>{" · awalan <code>query: </code>" if S["q_prefix"] else ""} → vektor berdimensi <b>{len(qv)}</b>, '
                   f'norma = {np.linalg.norm(qv):.3f}.<br><span class="muted">8 nilai pertama: [{vals}, …]</span></p>')
            + step(3, "Cosine similarity ke seluruh embedding dokumen",
                   f'<p>Karena vektor ternormalisasi, cosine = <i>dot product</i> terhadap <b>{len(S["chunks"])}</b> potongan (chunk) dari {len(IDS)} dokumen. 3 potongan tertinggi:</p><ol>{top_rows}</ol>')
            + step(4, "Skor dokumen &amp; peringkat",
                   "<p>" + ("Skor dokumen = skor <b>chunk terbaiknya</b> (max-pooling)." if rep == "max" else "Skor dokumen = kemiripan dengan embedding bagian awal dokumen (maks. 512 token).")
                   + " Dokumen diurutkan dari cosine tertinggi lalu diambil Top-K.</p>")
            + step(5, "Pembanding klasik (BM25 / TF-IDF)",
                   f'<p>Query diproses (case folding, hapus stopword, stemming Sastrawi) menjadi term: <b>{H.escape(", ".join(toks)) or "-"}</b>. '
                   f'Dokumen dinilai dari kecocokan kata dengan term tersebut, bukan dari kedekatan vektor.</p>')
            + step(6, "Hybrid: Reciprocal Rank Fusion", f"<p>RRF(d) = Σ 1 / (k + peringkat<sub>i</sub>(d)), k = {rrf_k}.</p>{ex}")
            + '</div><p class="muted note">Sistem menghitung kedekatan representasi vektor; ia tidak “memahami” makna seperti manusia, sehingga dapat keliru.</p>')


def table_html(df, fmt=3):
    cols = list(df.columns)
    best = {c: df[c].max() for c in cols if pd.api.types.is_numeric_dtype(df[c])}
    th = "".join(f"<th>{H.escape(str(c))}</th>" for c in cols)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for c in cols:
            v = r[c]
            tds.append(f'<td class="{"best" if c in best and abs(v - best[c]) < 1e-12 else ""}">{v:.{fmt}f}</td>'
                       if isinstance(v, (float, np.floating)) else f"<td class='l'>{H.escape(str(v))}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="tblwrap"><table class="tbl"><thead><tr>{th}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


# ----------------------------------------------------------------------------- gaya
CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');
:root{--bg:#FBF7F2;--card:#FFFFFF;--ink:#23332F;--muted:#6B7C77;--line:#E6DED3;--teal:#1F6F6A;--teal2:#2F8F87;--rose:#D9776B;--rose-bg:#FBE6E2;--sage:#E4F0EC;--mark:#FFE9A8;--shadow:0 1px 2px rgba(35,51,47,.06),0 8px 22px rgba(35,51,47,.07)}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,sans-serif}
.stApp{background:radial-gradient(900px 400px at 100% -10%,#F6E3DC 0%,transparent 60%),radial-gradient(800px 380px at -10% 0%,#DDEEE9 0%,transparent 55%),var(--bg)}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.6rem;max-width:1180px}
[data-testid="stSidebar"]>div:first-child{background:linear-gradient(185deg,#DCEDE8 0%,#EAF3EE 45%,#F8EFE6 100%);border-right:1px solid var(--line)}
[data-testid="stSidebar"] hr{border-color:rgba(31,111,106,.18)}
[data-testid="stSidebar"] [data-testid="stExpander"]{background:rgba(255,255,255,.65);border:1px solid var(--line);border-radius:14px}
.brand{display:flex;align-items:center;gap:12px;margin:2px 0 4px;padding:14px 14px;border-radius:18px;background:linear-gradient(135deg,#17625D,#2F8F87 70%,#E58B7E 150%);box-shadow:var(--shadow)}.brand .logo{width:44px;height:44px;border-radius:14px;background:rgba(255,255,255,.2);display:flex;align-items:center;justify-content:center;font-size:1.5rem}
.brand h2{font-family:'Fraunces',serif;font-size:1.35rem;margin:0;line-height:1.1;color:#fff}.brand small{opacity:.9;font-size:.76rem;color:#fff}
.sbstat{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:6px}.sbstat div{background:#fff;border:1px solid var(--line);border-radius:12px;padding:8px 10px;font-size:.74rem;color:var(--muted)}.sbstat b{display:block;font-size:1.2rem;font-family:'Fraunces',serif;color:var(--teal)}
.hero{padding:34px 34px 28px;border-radius:24px;margin-bottom:18px;position:relative;overflow:hidden;color:#fff;box-shadow:var(--shadow);
 background:radial-gradient(700px 260px at 90% -30%,rgba(255,255,255,.28),transparent 60%),linear-gradient(120deg,#17625D 0%,#2F8F87 58%,#E58B7E 135%)}
.hero:after{content:"";position:absolute;right:-60px;bottom:-90px;width:300px;height:300px;border-radius:50%;background:rgba(255,255,255,.08)}
.hero h1{font-family:'Fraunces',Georgia,serif;font-weight:600;font-size:2.35rem;line-height:1.12;margin:0 0 10px;color:#fff;padding:0}
.hero p{margin:0;max-width:720px;font-size:1.02rem;color:#fff;opacity:.96}
.hero .tags{margin-top:16px;display:flex;gap:8px;flex-wrap:wrap}.hero .tags span{background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.32);padding:3px 12px;border-radius:99px;font-size:.78rem;color:#fff}
[data-testid="stTextInput"] input{font-size:1.08rem;padding:.85rem 1.1rem;border-radius:16px;border:1.5px solid var(--line);background:#fff;box-shadow:var(--shadow)}
[data-testid="stTextInput"] input:focus{border-color:var(--teal2);box-shadow:0 0 0 3px rgba(47,143,135,.18)}
.stButton>button{border-radius:99px;border:1px solid var(--line);background:#fff;color:var(--ink);font-size:.82rem;padding:.25rem .9rem;transition:all .15s;box-shadow:none}
.stButton>button:hover{border-color:var(--teal2);background:var(--sage);color:var(--teal)}
.stButton>button p{white-space:normal;line-height:1.2;font-size:inherit}.stButton>button[kind="secondary"]{min-height:2.7rem;width:100%}
.stButton>button[kind="primary"] p{font-size:1.02rem}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,var(--teal),var(--teal2));color:#fff;border:none;font-weight:600;border-radius:16px;height:3.1rem;font-size:1rem;box-shadow:var(--shadow)}
.stButton>button[kind="primary"]:hover{filter:brightness(1.08);color:#fff}
.chiplabel{font-size:.82rem;color:var(--muted);margin:2px 0 6px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:14px 0 6px}@media(max-width:900px){.stats{grid-template-columns:repeat(2,1fr)}}
.stat{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:12px 16px;box-shadow:var(--shadow)}
.stat .k{font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}.stat .v{font-family:'Fraunces',serif;font-size:1.45rem;color:var(--teal);line-height:1.25}.stat .s{font-size:.76rem;color:var(--muted)}
[data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line)}
button[data-baseweb="tab"]{font-weight:600;border-radius:12px 12px 0 0;padding:.6rem 1.1rem}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--teal)}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--teal),var(--rose))!important;height:3px}
.card{display:flex;gap:14px;background:var(--card);border:1px solid var(--line);border-radius:18px;padding:16px 18px;margin:0 0 12px;box-shadow:var(--shadow);transition:transform .15s,border-color .15s}
.card:hover{transform:translateY(-2px);border-color:var(--teal2)}
.rank{flex:0 0 40px;height:40px;border-radius:13px;background:var(--sage);color:var(--teal);font-weight:700;display:flex;align-items:center;justify-content:center;font-family:'Fraunces',serif;font-size:1.1rem}
.card:first-child .rank{background:linear-gradient(135deg,var(--teal),var(--teal2));color:#fff}
.body{flex:1;min-width:0}.head{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
a.title{font-family:'Fraunces',Georgia,serif;font-size:1.22rem;font-weight:600;color:var(--ink)!important;text-decoration:none}a.title:hover{color:var(--teal)!important;text-decoration:underline}
.did{font-size:.74rem;color:var(--muted);background:var(--bg);border:1px solid var(--line);padding:1px 7px;border-radius:6px}
.score{display:flex;align-items:center;gap:9px;margin:7px 0 8px;font-size:.84rem;color:var(--muted)}.score b{color:var(--ink);font-variant-numeric:tabular-nums}
.bar{flex:0 0 140px;height:7px;background:var(--sage);border-radius:9px;overflow:hidden}.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--teal2),var(--rose));border-radius:9px}
.passage{margin:0 0 9px;line-height:1.65;font-size:.94rem;color:var(--ink)}
mark{background:var(--mark);color:inherit;padding:0 2px;border-radius:4px}
.why{display:flex;gap:6px;flex-wrap:wrap}.pill{font-size:.74rem;padding:2px 10px;border-radius:99px;border:1px solid var(--line);color:var(--muted)}
.pill.ok{background:var(--sage);color:var(--teal);border-color:transparent}.pill.vec{background:var(--rose-bg);color:#B8554A;border-color:transparent}.pill.hy{background:var(--bg);color:var(--ink)}.pill.cat{opacity:.85}
.gt{font-size:.74rem;font-weight:600;padding:1px 8px;border-radius:99px}.gt.yes{background:var(--sage);color:var(--teal)}.gt.no{background:var(--rose-bg);color:#B8554A}
.empty{text-align:center;padding:46px 20px;border:1.5px dashed #D8CCBC;border-radius:18px;color:var(--muted);background:rgba(255,255,255,.6)}.empty.err{color:#B8554A}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}@media(max-width:900px){.grid3{grid-template-columns:1fr}}
.grid3 h3{font-family:'Fraunces',serif;margin:6px 0 10px;color:var(--teal);padding:0}.grid3 small{color:var(--muted);font-weight:400;font-size:.75em}
.card.compact{padding:11px 12px;gap:10px;border-radius:14px}.card.compact .rank{flex-basis:30px;height:30px;font-size:.92rem;border-radius:10px}.card.compact a.title{font-size:1rem}.card.compact .score{margin:4px 0 0}.card.compact .bar{flex-basis:70px}
.cmpnote{background:var(--sage);border-radius:14px;padding:11px 15px;margin-bottom:14px;font-size:.9rem}
.steps{display:flex;flex-direction:column;gap:12px}.step{display:flex;gap:14px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px 18px;box-shadow:var(--shadow)}
.step .n{flex:0 0 32px;height:32px;border-radius:50%;background:linear-gradient(135deg,var(--teal),var(--teal2));color:#fff;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:.9rem}
.step h4{margin:0 0 4px;font-size:1rem;color:var(--teal);padding:0}.step p,.step ol{margin:4px 0;font-size:.92rem;line-height:1.55}.step ol{padding-left:18px}.step code{background:var(--bg);padding:1px 6px;border-radius:5px;font-size:.85em;color:var(--ink)}
.step .q{font-family:'Fraunces',serif;font-size:1.12rem}.muted{color:var(--muted);font-size:.86rem}.note{margin-top:12px}
.tblwrap{overflow-x:auto;margin:6px 0 14px;border-radius:14px;border:1px solid var(--line);box-shadow:var(--shadow)}.tbl{border-collapse:collapse;width:100%;font-size:.86rem;background:var(--card)}
.tbl th{background:var(--sage);color:var(--teal);text-align:right;padding:8px 10px;font-weight:600;white-space:nowrap}.tbl th:first-child,.tbl td.l{text-align:left}
.tbl td{padding:6px 10px;text-align:right;border-top:1px solid var(--line);font-variant-numeric:tabular-nums;color:var(--ink)}.tbl td.best{background:var(--sage);font-weight:700;color:var(--teal)}
h3,h4{font-family:'Fraunces',serif}.foot{text-align:center;color:var(--muted);font-size:.8rem;margin:34px 0 6px}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">🧴</div><div><h2>Panel Pencarian</h2><small>Semantic Search</small></div></div>', unsafe_allow_html=True)
    st.markdown("---")
    method = st.radio("Metode pada tab Hasil", METHODS, index=0)
    model_key = st.selectbox("Model embedding", MODELS, index=0)
    k = st.slider("Jumlah hasil (Top-K)", 5, 10, 5)
    with st.expander("Pengaturan lanjutan"):
        rep_label = st.radio("Representasi dokumen", list(REP_LABELS), index=0)
        rrf_k = st.slider("Konstanta RRF (k)", 10, 100, 60, 10)
        show_gt = st.checkbox("Tampilkan penilaian ground truth (bila query dikenal)", value=True)
    st.markdown("---")
    n_chunks = RUN.get("models", {}).get(model_key, {}).get("n_chunks", "-")
    st.markdown(f'<div class="sbstat"><div><b>{len(IDS)}</b>dokumen</div><div><b>{n_chunks}</b>chunk</div>'
                f'<div><b>{len(GT) or 20}</b>query uji</div><div><b>{len(MODELS)}</b>model</div></div>', unsafe_allow_html=True)
    st.caption("Data: Wikipedia Bahasa Indonesia (CC BY-SA 4.0). Bukan saran medis.")

# ----------------------------------------------------------------------------- halaman utama
st.markdown('<div class="hero"><h1>Pencarian Semantik<br>Kesehatan Kulit</h1>'
            '<p>Cari artikel dengan kalimat sehari-hari. Pertanyaan diubah menjadi vektor embedding, dibandingkan dengan 195 artikel Wikipedia '
            'Bahasa Indonesia, lalu dibandingkan dengan BM25, TF-IDF, dan Hybrid.</p>'
            '<div class="tags"><span>Sentence Transformers</span><span>Cosine similarity</span><span>BM25 · TF-IDF</span><span>Hybrid RRF</span></div></div>',
            unsafe_allow_html=True)

st.session_state.setdefault("query", "")
c1, c2 = st.columns([6, 1], vertical_alignment="bottom")
with c1:
    st.text_input("Query", key="query", placeholder="Tulis pertanyaan, mis. “penyakit akibat gigitan serangga”", label_visibility="collapsed")
with c2:
    st.button("Cari", type="primary", width="stretch")
st.markdown('<div class="chiplabel">Coba contoh query</div>', unsafe_allow_html=True)


def pick(q):
    st.session_state["query"] = q


for row in (EXAMPLES[:4], EXAMPLES[4:]):
    cols = st.columns(len(row))
    for col, q in zip(cols, row):
        col.button(q, key=f"ex_{q}", on_click=pick, args=(q,), width="stretch")

query = st.session_state["query"].strip()
EMPTY = ('<div class="empty">Ketik pertanyaan atau kata kunci di atas, atau pilih salah satu contoh query.<br>'
         '<span class="muted">Kalimat sehari-hari boleh, misalnya “penyakit akibat gigitan serangga”.</span></div>')
tabs = st.tabs(["🔎 Hasil", "⚖️ Bandingkan 3 metode", "⚙️ Cara kerja", "📊 Evaluasi", "ℹ️ Tentang"])

if query:
    rep = REP_LABELS[rep_label]
    t0 = time.time()
    try:
        S = load_sem(model_key)
        rank, passages, qv, sims = sem_search(S, query, rep)
        err = None
    except Exception as e:
        err = f'<div class="empty err">Model embedding gagal dimuat: {H.escape(type(e).__name__)}: {H.escape(str(e)[:200])}<br>Periksa koneksi internet / nama model.</div>'
    if err:
        with tabs[0]:
            st.markdown(err + cards(BM.search(query)[:k], "skor BM25", {}, query, show_gt), unsafe_allow_html=True)
    else:
        bm_all, tf_all = BM.search(query), TF.search(query)
        fused_all = rrf_fuse([bm_all, rank], k=rrf_k)
        fused = fused_all[:k]
        rb, rs = {d: i for i, (d, _) in enumerate(bm_all, 1)}, {d: i for i, (d, _) in enumerate(rank, 1)}
        if method == "Semantic Search":
            res, label, pas, ex, title = rank[:k], "cosine similarity", passages, None, f"Semantic · {S['key']}"
        elif method == "BM25":
            res, label, pas, ex, title = bm_all[:k], "skor BM25", {}, None, "BM25"
        elif method == "TF-IDF + Cosine":
            res, label, pas, ex, title = tf_all[:k], "cosine TF-IDF", {}, None, "TF-IDF + Cosine"
        else:
            res, label, pas, title = fused, "skor RRF", passages, f"Hybrid RRF · {S['key']}"
            ex = {d: f"peringkat BM25 #{rb.get(d, '-')} · Semantic #{rs.get(d, '-')}" for d, _ in fused}
        ms = (time.time() - t0) * 1000
        rel = GT.get(query.lower()) if show_gt else None
        nrel = f'{sum(1 for d, _ in res if d in rel)}/{k}' if rel else "-"
        sub = "Precision@K query ini" if rel else "query di luar ground truth"
        stats = ("".join(f'<div class="stat"><div class="k">{a}</div><div class="v">{b}</div><div class="s">{c}</div></div>' for a, b, c in [
            ("Metode", H.escape(title), f"Top-{k}"), ("Skor tertinggi", f"{res[0][1]:.4f}" if res else "-", label),
            ("Dokumen relevan", nrel, sub), ("Waktu", f"{ms:.0f} ms", "termasuk embedding query")]))
        with tabs[0]:
            st.markdown(f'<div class="stats">{stats}</div>', unsafe_allow_html=True)
            st.markdown(cards(res, label, pas, query, show_gt, extra=ex), unsafe_allow_html=True)
            if method.startswith("Semantic") or method.startswith("Hybrid"):
                st.caption("Teks = potongan (passage) dokumen dengan cosine similarity tertinggi terhadap query. Panjang bar relatif terhadap skor tertinggi.")
        with tabs[1]:
            sets = [{d for d, _ in lst[:k]} for lst in (bm_all, rank)]
            common = len(sets[0] & sets[1])
            verdict = "mirip" if common >= k - 1 else "berbeda cukup jauh" if common <= k // 2 else "sebagian beririsan"
            st.markdown(f'<div class="cmpnote">Top-{k} BM25 dan Semantic memuat <b>{common}</b> dokumen yang sama ({verdict}). '
                        f'Perhatikan dokumen yang hanya muncul di salah satu kolom.</div><div class="grid3">'
                        f'<div><h3>BM25</h3>{cards(bm_all[:k], "BM25", {}, query, show_gt, compact=True)}</div>'
                        f'<div><h3>Semantic <small>{S["key"]}</small></h3>{cards(rank[:k], "cosine", passages, query, show_gt, compact=True)}</div>'
                        f'<div><h3>Hybrid RRF</h3>{cards(fused, "RRF", passages, query, show_gt, compact=True)}</div></div>', unsafe_allow_html=True)
        with tabs[2]:
            st.markdown(steps_html(query, S, rep, qv, sims, bm_all, rank, rrf_k, fused_all), unsafe_allow_html=True)
else:
    for i in range(3):
        with tabs[i]:
            st.markdown(EMPTY, unsafe_allow_html=True)

# ----------------------------------------------------------------------------- tab evaluasi & tentang
with tabs[3]:
    st.markdown('<p class="muted">K konsisten (K=5 dan K=10) untuk semua metode, dengan query dan ground truth yang sama. Sel hijau = nilai tertinggi pada kolom. '
                'Dengan hanya 20 query, selisih kecil tidak boleh dibaca sebagai bukti satu metode selalu lebih baik.</p>', unsafe_allow_html=True)
    f_all = OUT / "hasil_metrik_rata2_semua.csv"
    if f_all.exists():
        d = pd.read_csv(f_all)
        long = d.melt("metode", ["P@5", "R@5", "MRR", "MAP@10", "nDCG@10"], var_name="metrik", value_name="nilai")
        pal = ["#9AA5A1", "#56B4E9", "#E69F00", "#009E73", "#D55E00", "#1F6F6A", "#CC79A7", "#882255"]
        ch = (alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
              .encode(x=alt.X("metrik:N", sort=["P@5", "R@5", "MRR", "MAP@10", "nDCG@10"], title=None, axis=alt.Axis(labelAngle=0)),
                      xOffset=alt.XOffset("metode:N", sort=d["metode"].tolist()),
                      y=alt.Y("nilai:Q", scale=alt.Scale(domain=[0, 1]), title="Rata-rata 20 query"),
                      color=alt.Color("metode:N", sort=d["metode"].tolist(), scale=alt.Scale(domain=d["metode"].tolist(), range=pal[:len(d)]),
                                      legend=alt.Legend(orient="bottom", columns=2, title=None)),
                      tooltip=["metode", "metrik", alt.Tooltip("nilai:Q", format=".3f")])
              .properties(height=360).configure_view(strokeWidth=0).configure_axis(grid=True, gridColor="#EFE8DE", labelColor="#6B7C77", titleColor="#6B7C77"))
        st.altair_chart(ch, width="stretch")
    for title, f in [("Rata-rata seluruh query (20)", "hasil_metrik_rata2_semua.csv"), ("Query kata kunci (Q1–Q15)", "hasil_metrik_rata2_kata_kunci.csv"),
                     ("Query parafrase (Q16–Q20)", "hasil_metrik_rata2_parafrase.csv"), ("Ablasi representasi dokumen", "hasil_ablasi_agregasi.csv")]:
        if (OUT / f).exists():
            st.markdown(f"### {title}")
            st.markdown(table_html(pd.read_csv(OUT / f)), unsafe_allow_html=True)
    for f, cap in (("grafik_ap_per_query.png", "AP@10 per query"), ("pca_embedding.png", "Ruang embedding dokumen (PCA 2-D)")):
        if (OUT / f).exists():
            st.image(str(OUT / f), caption=cap, width="stretch")

with tabs[4]:
    v = RUN.get("versions", {})
    rows = "".join(f'<tr><td class="l">{k_}</td><td class="l"><code>{H.escape(m["name"])}</code></td><td>{m["emb_dim"]}</td><td>{m["n_chunks"]}</td>'
                   f'<td class="l"><a href="{m["source"]}" target="_blank">sumber</a></td></tr>' for k_, m in RUN.get("models", {}).items())
    ver = " · ".join(f"{k_} {v[k_]}" for k_ in ("python", "sentence-transformers", "torch", "scikit-learn") if k_ in v)
    st.markdown('<h3>Koleksi &amp; metode</h3><p>195 artikel Wikipedia Bahasa Indonesia bertema kesehatan kulit (hasil crawling Tugas 1, lisensi CC BY-SA 4.0), '
                '20 query dengan ground truth manual. Pembanding klasik: BM25 (k1=1,2; b=0,75) dan TF-IDF + cosine dari Tugas 2. '
                'Pengayaan: Hybrid Search dengan Reciprocal Rank Fusion (k=60).</p>'
                f'<h3>Model embedding</h3><div class="tblwrap"><table class="tbl"><thead><tr><th>kunci</th><th>model</th><th>dim</th><th>chunk</th><th>sumber</th></tr></thead><tbody>{rows}</tbody></table></div>'
                f'<p class="muted">Pustaka: {ver}</p><h3>Catatan</h3><ul><li>Dokumen dipecah menjadi potongan ±150 kata (model E5) agar tidak terpotong batas input model; skor dokumen = potongan terbaiknya.</li>'
                '<li>Sistem menghitung kedekatan vektor, bukan memahami makna seperti manusia. Hasil dapat keliru, terutama bila query ambigu.</li>'
                '<li>Isi koleksi berasal dari Wikipedia dan <b>bukan saran medis</b>.</li></ul>', unsafe_allow_html=True)

st.markdown('<div class="foot">Tugas 3 Temu Kembali Informasi · Ika Kurniati · 202310370311381 · Informatika UMM · Data: Wikipedia ID (CC BY-SA 4.0) · Bukan saran medis</div>', unsafe_allow_html=True)
