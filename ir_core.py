"""
ir_core.py - Inti pencarian klasik + utilitas evaluasi (dipakai notebook & aplikasi)
===================================================================================
Isi:
  * preprocess()       : case folding -> normalisasi -> tokenisasi -> stopword -> stemming Sastrawi
                         (identik dengan Tugas 2, supaya hasil klasik dapat dibandingkan apa adanya)
  * BM25, TFIDF        : implementasi sendiri, parameter & rumus sama dengan Tugas 2
  * rrf_fuse()         : Reciprocal Rank Fusion  RRF(d) = sum_i 1/(k + rank_i(d))
  * chunk_text()       : memecah dokumen panjang menjadi potongan (passage) berjendela kata
  * metrik evaluasi    : P@K, R@K, MRR, AP/MAP@K, nDCG@K
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

# ----------------------------------------------------------------------------- prapemrosesan
STOPWORDS = set("""
yang dan di ke dari untuk pada dengan ini itu adalah ialah atau juga dapat
akan oleh sebagai dalam karena tidak ada lebih sangat bisa saat secara serta
tersebut antara hingga sampai telah sudah belum masih sedang pernah harus
perlu boleh mungkin agar supaya jika bila apabila ketika sehingga sehingga
namun tetapi tapi melainkan sedangkan sementara walaupun meskipun
yaitu yakni misalnya seperti contohnya antara lain
saya aku kami kita kamu anda dia ia mereka nya
sebuah suatu para setiap semua seluruh beberapa banyak sering kadang
sama lain lainnya satu dua tiga
sebelum sesudah setelah selama selain terhadap tentang bagi demi
dll dsb dst dengan melalui menjadi merupakan memiliki mempunyai
pun lah kah tah
oleh karena itu maka pula lagi hanya saja bahkan
mana apa siapa bagaimana kapan dimana mengapa
dapatkah akan kini sini situ sana
""".split())

_stemmer = None
_stem_cache = {}
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_CITE = re.compile(r"\[\s*[\w\s,\-–]{1,12}\s*\]")
_RE_NONALPHA = re.compile(r"[^a-z\s]")
_RE_SPACE = re.compile(r"\s+")


def stem_word(word):
    global _stemmer
    if word not in _stem_cache:
        if _stemmer is None:
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
            _stemmer = StemmerFactory().create_stemmer()
        _stem_cache[word] = _stemmer.stem(word)
    return _stem_cache[word]


def preprocess(text):
    """teks mentah -> list token akhir (lowercase, tanpa angka/tanda baca, tanpa stopword, di-stem)."""
    if not isinstance(text, str) or not text.strip():
        return []
    t = text.lower()
    t = _RE_URL.sub(" ", t)
    t = _RE_CITE.sub(" ", t)
    t = re.sub(r"[-–—/]", " ", t)
    t = _RE_NONALPHA.sub(" ", t)
    toks = [w for w in _RE_SPACE.sub(" ", t).strip().split() if w not in STOPWORDS and len(w) >= 2]
    stemmed = [stem_word(w) for w in toks]
    return [w for w in stemmed if len(w) >= 2 and w not in STOPWORDS]


# ----------------------------------------------------------------------------- inverted index
def build_index(doc_ids, doc_tokens):
    index = defaultdict(dict)                      # term -> {doc_id: tf}
    doc_len = {}
    for d, toks in zip(doc_ids, doc_tokens):
        doc_len[d] = len(toks)
        for term, tf in Counter(toks).items():
            index[term][d] = tf
    return dict(index), doc_len


def _sorted(scores):
    # urut skor turun; seri diputus oleh doc_id (sama dengan Tugas 2 agar angkanya identik)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class BM25:
    """BM25 = sum IDF(t) * f(k1+1)/(f+K_D);  K_D = k1(1-b+b|D|/avgdl);  IDF = ln(1+(N-df+0.5)/(df+0.5))"""

    def __init__(self, doc_ids, doc_tokens, k1=1.2, b=0.75):
        self.index, self.doc_len = build_index(doc_ids, doc_tokens)
        self.N = len(doc_ids)
        self.avgdl = sum(self.doc_len.values()) / self.N
        self.k1, self.b = k1, b
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.index.items()}

    def search(self, query, k=None):
        scores = {}
        for t in set(preprocess(query)):
            if t not in self.index:
                continue
            for d, f in self.index[t].items():
                K = self.k1 * (1 - self.b + self.b * self.doc_len[d] / self.avgdl)
                scores[d] = scores.get(d, 0.0) + self.idf[t] * f * (self.k1 + 1) / (f + K)
        r = _sorted(scores)
        return r[:k] if k else r


class TFIDF:
    """TF = f (linear); IDF = log10(N/df); cosine(q,d) = q.d / (|q||d|)  (sama dengan Tugas 2)"""

    def __init__(self, doc_ids, doc_tokens):
        self.index, self.doc_len = build_index(doc_ids, doc_tokens)
        self.N = len(doc_ids)
        self.idf = {t: math.log10(self.N / len(p)) for t, p in self.index.items()}
        sq = Counter()
        for t, p in self.index.items():
            for d, f in p.items():
                sq[d] += (f * self.idf[t]) ** 2
        self.norm = {d: math.sqrt(v) for d, v in sq.items()}

    def search(self, query, k=None):
        q = {t: f * self.idf[t] for t, f in Counter(preprocess(query)).items() if t in self.idf}
        qn = math.sqrt(sum(w * w for w in q.values()))
        if qn == 0:
            return []
        dot = Counter()
        for t, wq in q.items():
            for d, f in self.index[t].items():
                dot[d] += wq * f * self.idf[t]
        scores = {d: v / (qn * self.norm[d]) for d, v in dot.items() if v > 0 and self.norm.get(d, 0) > 0}
        r = _sorted(scores)
        return r[:k] if k else r


# ----------------------------------------------------------------------------- hybrid
def rrf_fuse(rankings, k=60, top=None):
    """
    rankings: list of ranked lists [(doc_id, skor), ...] (urutan = peringkat 1,2,3,...)
    RRF(d) = sum_i 1 / (k + rank_i(d)); dokumen yang tidak muncul di suatu daftar tidak menyumbang skor.
    """
    fused = defaultdict(float)
    for ranked in rankings:
        for rank, (d, _) in enumerate(ranked, 1):
            fused[d] += 1.0 / (k + rank)
    r = _sorted(fused)
    return r[:top] if top else r


# ----------------------------------------------------------------------------- chunking
def chunk_text(text, chunk_words=150, overlap=30, max_chunks=60):
    """Pecah teks menjadi potongan berjendela kata (dengan tumpang-tindih) agar tidak terpotong oleh batas panjang model."""
    words = str(text).split()
    if len(words) <= chunk_words:
        return [" ".join(words)]
    step = max(1, chunk_words - overlap)
    chunks = []
    for s in range(0, len(words), step):
        chunks.append(" ".join(words[s:s + chunk_words]))
        if s + chunk_words >= len(words) or len(chunks) >= max_chunks:
            break
    return chunks


# ----------------------------------------------------------------------------- metrik
def precision_at_k(ranked, rel, k):
    return sum(1 for d in ranked[:k] if d in rel) / k


def recall_at_k(ranked, rel, k):
    return sum(1 for d in ranked[:k] if d in rel) / len(rel) if rel else 0.0


def reciprocal_rank(ranked, rel):
    for i, d in enumerate(ranked, 1):
        if d in rel:
            return 1.0 / i
    return 0.0


def average_precision(ranked, rel, k=None):
    """AP@K = (1/min(|rel|,K)) * sum_{i<=K} P@i * rel_i  ; k=None -> seluruh peringkat (AP biasa)."""
    cut = ranked[:k] if k else ranked
    hit, s = 0, 0.0
    for i, d in enumerate(cut, 1):
        if d in rel:
            hit += 1
            s += hit / i
    denom = min(len(rel), k) if k else len(rel)
    return s / denom if denom else 0.0


def ndcg_at_k(ranked, rel, k):
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in rel)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / idcg if idcg else 0.0


def evaluate_ranking(ranked, rel, ks=(5, 10)):
    row = {}
    for k in ks:
        row[f"P@{k}"] = precision_at_k(ranked, rel, k)
        row[f"R@{k}"] = recall_at_k(ranked, rel, k)
    row["MRR"] = reciprocal_rank(ranked, rel)
    row[f"AP@{max(ks)}"] = average_precision(ranked, rel, max(ks))
    row["AP(full)"] = average_precision(ranked, rel)
    row[f"nDCG@{max(ks)}"] = ndcg_at_k(ranked, rel, max(ks))
    return row
