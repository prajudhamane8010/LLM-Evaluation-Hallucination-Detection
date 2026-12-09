import io
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extract_text(filename, content):
    if filename.lower().endswith(".txt"):
        return content.decode("utf-8", errors="ignore")
    if filename.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(content))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError(f"Could not read {filename}: {exc}")
    return ""

def chunk_text(text, size=850, overlap=120):
    words = re.findall(r"\S+", text)
    chunks, start = [], 0
    while start < len(words):
        part = " ".join(words[start:start + size])
        if part.strip():
            chunks.append(part)
        start += max(1, size - overlap)
    return chunks

def index_documents(documents):
    chunks = []
    for filename, content in documents:
        text = extract_text(filename, content)
        for i, chunk in enumerate(chunk_text(text)):
            chunks.append({"source": filename, "chunk": i + 1, "text": chunk})
    return chunks

def retrieve_context(query, chunks, top_k=3):
    if not chunks:
        return []
    corpus = [x["text"] for x in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = scores.argsort()[::-1][:top_k]
    return [{**chunks[i], "score": float(scores[i])} for i in ranked if scores[i] > 0]
