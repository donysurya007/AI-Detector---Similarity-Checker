"""
Antarmuka Web Sederhana (KISS & Self-Contained) untuk AI Text Detector & AI Similarity Checker
Mendukung upload file: PDF (.pdf), Word (.doc, .docx), dan Teks (.txt)

Cara menjalankan (cukup 1 file app.py ini saja):
    pip install streamlit pypdf python-docx
    streamlit run app.py
"""

import io
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

SUPPORTED_TYPES = ["pdf", "doc", "docx", "txt"]

MODEL_OPTIONS = {
    "Bahasa Indonesia (cahya/gpt2-small-indonesian-522M)": "cahya/gpt2-small-indonesian-522M",
    "Bahasa Inggris (gpt2)": "gpt2",
}


# ==============================================================================
# DATA MODELS & UTILITAS TEKS
# ==============================================================================
@dataclass
class DetectionResult:
    ai_probability: float
    label: str
    mode: str
    perplexity: Optional[float]
    burstiness: float
    lexical_diversity: float
    sentence_count: int
    word_count: int


@dataclass
class SentenceMatch:
    sentence_1: str
    sentence_2: str
    similarity: float


@dataclass
class SimilarityResult:
    overall_similarity: float
    category: str
    mode: str
    top_matches: List[SentenceMatch]


def split_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 0]


def tokenize_words(text: str) -> List[str]:
    return re.findall(r"\b[a-zA-ZÀ-ÿ0-9']+\b", text.lower())


# ==============================================================================
# EKSTRAKSI FILE (.txt, .pdf, .docx, .doc)
# ==============================================================================
def extract_text_from_file(uploaded_file) -> str:
    """Mengekstrak teks dari file upload (.txt, .pdf, .docx, .doc)."""
    filename = uploaded_file.name
    ext = Path(filename).suffix.lower()
    raw_bytes = uploaded_file.getvalue()

    if ext == ".txt":
        return raw_bytes.decode("utf-8", errors="replace")

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("Library 'pypdf' belum terpasang. Jalankan: pip install pypdf") from exc

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    if ext == ".docx":
        try:
            import docx
        except ImportError as exc:
            raise ImportError(
                "Library 'python-docx' belum terpasang. Jalankan: pip install python-docx"
            ) from exc

        document = docx.Document(io.BytesIO(raw_bytes))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        return "\n".join(paragraphs).strip()

    if ext == ".doc":
        return _extract_legacy_doc(raw_bytes, filename)

    raise ValueError(f"Format file '{ext}' tidak didukung.")


def _extract_legacy_doc(raw_bytes: bytes, filename: str) -> str:
    """Mengekstrak teks dari file .doc lama menggunakan antiword atau LibreOffice."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / filename
        tmp_path.write_bytes(raw_bytes)

        if shutil.which("antiword"):
            proc = subprocess.run(
                ["antiword", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()

        soffice = shutil.which("libreoffice") or shutil.which("soffice")
        if soffice:
            proc = subprocess.run(
                [soffice, "--headless", "--convert-to", "txt:Text", "--outdir", tmpdir, str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=45,
                env={**os.environ, "HOME": tmpdir},
            )
            txt_out = tmp_path.with_suffix(".txt")
            if proc.returncode == 0 and txt_out.exists():
                return txt_out.read_text(encoding="utf-8", errors="replace").strip()

    raise RuntimeError(
        "Format .doc (Word lama) membutuhkan 'antiword' atau 'LibreOffice' di sistem Anda. "
        "Atau silakan simpan ulang file sebagai .docx / .pdf."
    )


# ==============================================================================
# CACHE MODEL (AGAR CEPAT DI STREAMLIT)
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model bahasa...")
def _load_causal_lm(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_resource(show_spinner="Memuat model kemiripan semantik...")
def _load_sentence_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


# ==============================================================================
# AI TEXT DETECTOR
# ==============================================================================
def _stylometric_metrics(text: str) -> dict:
    sentences = split_sentences(text)
    words = tokenize_words(text)
    if not sentences or not words:
        raise ValueError("Teks terlalu pendek atau kosong untuk dianalisis.")

    lengths = [len(tokenize_words(s)) for s in sentences]
    avg_len = statistics.mean(lengths)
    std_len = statistics.stdev(lengths) if len(lengths) > 1 else 0.0
    burstiness = (std_len / avg_len) if avg_len > 0 else 0.0
    ttr = len(set(words)) / len(words)

    trigrams = [tuple(words[i : i + 3]) for i in range(max(0, len(words) - 2))]
    rep_count = sum(c - 1 for c in Counter(trigrams).values() if c > 1)
    rep_rate = rep_count / max(1, len(trigrams))

    return {
        "sentence_count": len(sentences),
        "word_count": len(words),
        "burstiness": round(burstiness, 4),
        "lexical_diversity": round(ttr, 4),
        "repetition_rate": round(rep_rate, 4),
        "sentences": sentences,
    }


def _label_ai(prob: float) -> str:
    if prob >= 65:
        return "Kemungkinan Besar Ditulis AI"
    if prob >= 40:
        return "Campuran / Tidak Pasti (Perlu Tinjauan)"
    return "Kemungkinan Besar Ditulis Manusia"


def detect_heuristic(text: str) -> DetectionResult:
    m = _stylometric_metrics(text)
    burst_score = max(0.0, min(1.0, (0.55 - m["burstiness"]) / 0.40))
    expected_ttr = 0.78 if m["word_count"] < 250 else 0.60
    ttr_score = max(0.0, min(1.0, (expected_ttr - m["lexical_diversity"]) / 0.25))
    rep_score = min(1.0, m["repetition_rate"] * 8.0)

    combined = (0.70 * burst_score) + (0.20 * ttr_score) + (0.10 * rep_score)
    ai_prob = round(max(5.0, min(95.0, combined * 100.0)), 2)

    return DetectionResult(
        ai_probability=ai_prob,
        label=_label_ai(ai_prob),
        mode="heuristic",
        perplexity=None,
        burstiness=m["burstiness"],
        lexical_diversity=m["lexical_diversity"],
        sentence_count=m["sentence_count"],
        word_count=m["word_count"],
    )


def detect_transformer(text: str, model_name: str = "cahya/gpt2-small-indonesian-522M") -> DetectionResult:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Mode 'transformer' membutuhkan 'transformers' dan 'torch'. "
            "Install dengan: pip install transformers torch"
        ) from exc

    m = _stylometric_metrics(text)
    tokenizer, model, device = _load_causal_lm(model_name)

    def calc_ppl(segment: str) -> float:
        enc = tokenizer(segment, return_tensors="pt", truncation=True, max_length=1024)
        ids = enc.input_ids.to(device)
        if ids.size(1) < 2:
            return 50.0
        with torch.no_grad():
            loss = model(ids, labels=ids).loss.item()
        return math.exp(min(loss, 20.0))

    overall_ppl = calc_ppl(text)
    sent_ppls = [calc_ppl(s) for s in m["sentences"] if len(s.split()) >= 4]
    ppl_std = statistics.stdev(sent_ppls) if len(sent_ppls) > 1 else 0.0

    # Kalibrasi skala perplexity sesuai model bahasa (Indonesia vs Inggris)
    is_indo = "indonesian" in model_name.lower()
    ppl_upper, ppl_span = (150.0, 110.0) if is_indo else (90.0, 70.0)
    var_upper, var_span = (80.0, 65.0) if is_indo else (45.0, 40.0)

    ppl_score = max(0.0, min(1.0, (ppl_upper - overall_ppl) / ppl_span))
    burst_score = max(0.0, min(1.0, (0.55 - m["burstiness"]) / 0.40))
    ppl_var_score = max(0.0, min(1.0, (var_upper - ppl_std) / var_span))

    combined = (0.55 * ppl_score) + (0.20 * ppl_var_score) + (0.25 * burst_score)
    ai_prob = round(max(1.0, min(99.0, combined * 100.0)), 2)

    return DetectionResult(
        ai_probability=ai_prob,
        label=_label_ai(ai_prob),
        mode=f"transformer ({model_name})",
        perplexity=round(overall_ppl, 2),
        burstiness=m["burstiness"],
        lexical_diversity=m["lexical_diversity"],
        sentence_count=m["sentence_count"],
        word_count=m["word_count"],
    )


def analyze_text(
    text: str,
    mode: str = "auto",
    model_name: str = "cahya/gpt2-small-indonesian-522M",
) -> DetectionResult:
    if mode == "heuristic":
        return detect_heuristic(text)
    if mode == "transformer":
        return detect_transformer(text, model_name=model_name)
    try:
        return detect_transformer(text, model_name=model_name)
    except ImportError:
        return detect_heuristic(text)


# ==============================================================================
# AI SIMILARITY CHECKER
# ==============================================================================
def _cosine_dict(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    common = set(v1.keys()) & set(v2.keys())
    dot = sum(v1[k] * v2[k] for k in common)
    n1 = math.sqrt(sum(v * v for v in v1.values()))
    n2 = math.sqrt(sum(v * v for v in v2.values()))
    return (dot / (n1 * n2)) if (n1 > 0 and n2 > 0) else 0.0


def _tfidf_vectors(docs: List[str]) -> List[Dict[str, float]]:
    tokenized: List[List[str]] = []
    for doc in docs:
        w = tokenize_words(doc)
        bi = [f"{w[i]}_{w[i + 1]}" for i in range(max(0, len(w) - 1))]
        tokenized.append(w + bi)

    df: Counter = Counter()
    for tokens in tokenized:
        df.update(set(tokens))

    n_docs = len(tokenized)
    vectors: List[Dict[str, float]] = []
    for tokens in tokenized:
        tf = Counter(tokens)
        total = max(1, len(tokens))
        vectors.append({
            term: (cnt / total) * (math.log((1 + n_docs) / (1 + df[term])) + 1.0)
            for term, cnt in tf.items()
        })
    return vectors


def _classify_similarity(score: float) -> str:
    if score >= 75:
        return "Kemiripan Sangat Tinggi (Indikasi Duplikasi / Parafrase Kuat)"
    if score >= 45:
        return "Kemiripan Sedang (Beberapa Gagasan / Struktur Serupa)"
    if score >= 20:
        return "Kemiripan Rendah (Topik Terkait)"
    return "Berbeda (Kemiripan Minimal)"


def check_similarity_lexical(text1: str, text2: str, top_k: int = 5) -> SimilarityResult:
    doc_vecs = _tfidf_vectors([text1, text2])
    overall = round(_cosine_dict(doc_vecs[0], doc_vecs[1]) * 100.0, 2)

    s1_list, s2_list = split_sentences(text1), split_sentences(text2)
    matches: List[SentenceMatch] = []
    if s1_list and s2_list:
        s_vecs = _tfidf_vectors(s1_list + s2_list)
        v1_list, v2_list = s_vecs[: len(s1_list)], s_vecs[len(s1_list) :]
        for i, s1 in enumerate(s1_list):
            best_sim, best_s2 = 0.0, ""
            for j, s2 in enumerate(s2_list):
                sim = _cosine_dict(v1_list[i], v2_list[j])
                if sim > best_sim:
                    best_sim, best_s2 = sim, s2
            if best_sim > 0.0:
                matches.append(SentenceMatch(s1, best_s2, round(best_sim * 100.0, 2)))

    matches.sort(key=lambda m: m.similarity, reverse=True)
    return SimilarityResult(overall, _classify_similarity(overall), "lexical (TF-IDF Cosine)", matches[:top_k])


def check_similarity_semantic(
    text1: str,
    text2: str,
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    top_k: int = 5,
) -> SimilarityResult:
    try:
        from sentence_transformers import util
    except ImportError as exc:
        raise ImportError(
            "Mode 'semantic' membutuhkan 'sentence-transformers'. "
            "Install dengan: pip install sentence-transformers"
        ) from exc

    model = _load_sentence_model(model_name)
    emb = model.encode([text1, text2], convert_to_tensor=True)
    overall = round(max(0.0, min(1.0, float(util.cos_sim(emb[0], emb[1]).item()))) * 100.0, 2)

    s1_list, s2_list = split_sentences(text1), split_sentences(text2)
    matches: List[SentenceMatch] = []
    if s1_list and s2_list:
        e1 = model.encode(s1_list, convert_to_tensor=True)
        e2 = model.encode(s2_list, convert_to_tensor=True)
        sim_matrix = util.cos_sim(e1, e2)
        for i, s1 in enumerate(s1_list):
            row = sim_matrix[i]
            best_j = int(row.argmax().item())
            score = round(max(0.0, min(1.0, float(row[best_j].item()))) * 100.0, 2)
            matches.append(SentenceMatch(s1, s2_list[best_j], score))

    matches.sort(key=lambda m: m.similarity, reverse=True)
    return SimilarityResult(overall, _classify_similarity(overall), f"semantic ({model_name})", matches[:top_k])


def compare_texts(text1: str, text2: str, mode: str = "auto") -> SimilarityResult:
    if mode == "lexical":
        return check_similarity_lexical(text1, text2)
    if mode == "semantic":
        return check_similarity_semantic(text1, text2)
    try:
        return check_similarity_semantic(text1, text2)
    except ImportError:
        return check_similarity_lexical(text1, text2)


# ==============================================================================
# STREAMLIT WEB UI (KISS)
# ==============================================================================
def get_input_text(label: str, key_prefix: str) -> str:
    uploaded = st.file_uploader(
        f"Upload file untuk {label} (.pdf, .doc, .docx, .txt)",
        type=SUPPORTED_TYPES,
        key=f"{key_prefix}_file",
    )
    if uploaded is not None:
        try:
            extracted = extract_text_from_file(uploaded)
            st.caption(f"File dimuat: **{uploaded.name}** ({len(extracted.split())} kata)")
            return extracted
        except Exception as err:
            st.error(f"Gagal membaca {uploaded.name}: {err}")
            return ""

    return st.text_area(
        f"Atau tempel teks {label} di sini:",
        height=180,
        key=f"{key_prefix}_text",
        placeholder="Masukkan atau tempel teks...",
    )


def main() -> None:
    st.set_page_config(page_title="AI Detector & Similarity", page_icon="🔍", layout="centered")
    st.title("🔍 AI Detector & Similarity Checker")
    st.caption("Unggah file PDF, Word (.doc/.docx), TXT, atau tempel teks langsung.")

    tab_detector, tab_similarity = st.tabs(["🤖 AI Text Detector", "📄 AI Similarity Checker"])

    with tab_detector:
        text_input = get_input_text("Deteksi AI", "det")
        col_mode, col_lang = st.columns(2)
        with col_mode:
            det_mode = st.selectbox(
                "Mode Deteksi",
                options=["auto", "heuristic", "transformer"],
                index=0,
                help="'auto' memakai transformer jika tersedia, atau otomatis ke heuristic.",
            )
        with col_lang:
            model_label = st.selectbox(
                "Model Bahasa (untuk Transformer)",
                options=list(MODEL_OPTIONS.keys()),
                index=0,
            )

        if st.button("Analisis Teks", type="primary", use_container_width=True):
            if not text_input.strip():
                st.warning("Silakan unggah file atau masukkan teks terlebih dahulu.")
            else:
                with st.spinner("Menganalisis teks..."):
                    try:
                        res = analyze_text(
                            text_input,
                            mode=det_mode,
                            model_name=MODEL_OPTIONS[model_label],
                        )
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Probabilitas AI", f"{res.ai_probability}%")
                        col2.metric("Burstiness (CV)", f"{res.burstiness}")
                        col3.metric("Variasi Kata (TTR)", f"{res.lexical_diversity}")

                        if res.ai_probability >= 65:
                            st.error(f"**Hasil:** {res.label}")
                        elif res.ai_probability >= 40:
                            st.warning(f"**Hasil:** {res.label}")
                        else:
                            st.success(f"**Hasil:** {res.label}")

                        info = f"Mode: `{res.mode}` | Kalimat: {res.sentence_count} | Kata: {res.word_count}"
                        if res.perplexity is not None:
                            info += f" | Perplexity: {res.perplexity}"
                        st.caption(info)
                    except Exception as err:
                        st.error(f"Terjadi kesalahan: {err}")

    with tab_similarity:
        col_left, col_right = st.columns(2)
        with col_left:
            text1 = get_input_text("Dokumen 1", "sim1")
        with col_right:
            text2 = get_input_text("Dokumen 2", "sim2")

        sim_mode = st.selectbox(
            "Mode Kemiripan",
            options=["auto", "lexical", "semantic"],
            index=0,
            help="'auto' memakai semantic embeddings jika tersedia, atau otomatis ke lexical TF-IDF.",
        )

        if st.button("Cek Kemiripan", type="primary", use_container_width=True):
            if not text1.strip() or not text2.strip():
                st.warning("Harap isi atau unggah kedua dokumen terlebih dahulu.")
            else:
                with st.spinner("Menghitung kemiripan..."):
                    try:
                        res = compare_texts(text1, text2, mode=sim_mode)
                        st.metric("Skor Kemiripan Keseluruhan", f"{res.overall_similarity}%")
                        st.info(f"**Kategori:** {res.category}  \n*Mode: `{res.mode}`*")

                        if res.top_matches:
                            st.subheader("Pasangan Kalimat Paling Mirip")
                            for idx, match in enumerate(res.top_matches, start=1):
                                with st.expander(f"{idx}. Kemiripan {match.similarity}%"):
                                    st.markdown(f"**Dokumen 1:** {match.sentence_1}")
                                    st.markdown(f"**Dokumen 2:** {match.sentence_2}")
                    except Exception as err:
                        st.error(f"Terjadi kesalahan: {err}")


if __name__ == "__main__":
    main()