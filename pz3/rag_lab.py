from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable

import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import CountVectorizer

BASE_URL = "http://127.0.0.1:11434"
LLM_MODEL = "qwen2.5:1.5b"
EMBEDDING_MODEL = "bge-m3:latest"
PDF_PATH = Path(__file__).parent / "data" / "rag_assignment.pdf"
CACHE_PATH = Path(__file__).parent / ".venv" / "generation_cache.json"

ORIGINAL_PROMPT = """Ответь на вопрос по предложенному контексту.

Контекст:
{context}

Вопрос: {question}
Ответ:"""

STRICT_PROMPT = """Ты отвечаешь на вопросы исключительно по переданному контексту из PDF.
Не используй внешние знания и не добавляй сведения, которых нет в контексте.
Если контекста недостаточно, напиши ровно: «В документе недостаточно сведений для ответа».
Отвечай кратко и полностью на русском языке.

Предыдущий диалог (не является источником фактов):
{history}

Контекст:
{context}

Вопрос: {question}
Ответ:"""

CITATION_PROMPT = """Ответь на вопрос только по контексту, кратко, на русском языке.
После каждого фактического утверждения поставь ссылку строго в формате [Фрагмент N, стр. P].
Бери N и P только из заголовков переданных фрагментов. Не выдумывай источники.
Если ответа нет в контексте, напиши: «В документе недостаточно сведений для ответа».

Контекст:
{context}

Вопрос: {question}
Ответ со ссылками:"""

REWRITE_PROMPT = """Преобразуй последний вопрос в самостоятельный поисковый запрос.
Раскрой местоимения и ссылки по истории. Не отвечай на вопрос, не добавляй новые факты.
Выведи только один поисковый запрос на русском языке.

История:
{history}

Последний вопрос: {question}
Самостоятельный запрос:"""


def normalize_text(text: str) -> str:
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def comparison_text(text: str) -> str:
    return normalize_text(text).replace(" ", "")


def load_pages(path: Path = PDF_PATH) -> list[Document]:
    pages = PyPDFLoader(str(path)).load()
    for page in pages:
        page.metadata["source"] = path.name
        page.metadata["pdf_page"] = page.metadata["page"] + 1
    return pages


def split_pages(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks: list[Document] = []
    for page in pages:
        page_chunks = splitter.split_documents([page])
        for chunk in page_chunks:
            chunk.metadata = dict(page.metadata, **chunk.metadata)
            chunk.metadata["chunk_id"] = str(len(chunks) + 1)
            chunks.append(chunk)
    return chunks


def create_models() -> tuple[ChatOllama, OllamaEmbeddings]:
    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=BASE_URL,
        temperature=0,
        num_predict=180,
    )
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=BASE_URL)
    return llm, embeddings


class DenseIndex:
    def __init__(
        self,
        documents: list[Document],
        embeddings: OllamaEmbeddings,
        vectors: np.ndarray | None = None,
    ) -> None:
        self.documents = documents
        self.embeddings = embeddings
        self.vectors = (
            np.asarray(embeddings.embed_documents([doc.page_content for doc in documents]), dtype=np.float32)
            if vectors is None
            else np.asarray(vectors, dtype=np.float32)
        )
        self._query_cache: dict[str, np.ndarray] = {}
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self._normalized = self.vectors / np.maximum(norms, 1e-12)

    def subset(self, count: int) -> "DenseIndex":
        return DenseIndex(self.documents[:count], self.embeddings, self.vectors[:count])

    def search(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        if not self.documents:
            return []
        if query not in self._query_cache:
            self._query_cache[query] = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        vector = self._query_cache[query]
        norm = np.linalg.norm(vector)
        if norm == 0:
            return []
        scores = self._normalized @ (vector / norm)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.documents[index], float(scores[index])) for index in order]


class BinaryBowIndex:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.vectorizer = CountVectorizer(
            lowercase=True,
            binary=True,
            token_pattern=r"(?u)\b[\w-]+\b",
        )
        self.vectors = self.vectorizer.fit_transform([doc.page_content for doc in documents])
        norms = np.sqrt(self.vectors.multiply(self.vectors).sum(axis=1)).A1
        self._norms = np.maximum(norms, 1e-12)

    def search(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        query_vector = self.vectorizer.transform([query])
        query_norm = float(np.sqrt(query_vector.multiply(query_vector).sum()))
        if query_norm == 0:
            return []
        scores = (self.vectors @ query_vector.T).toarray().ravel()
        scores = scores / (self._norms * query_norm)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.documents[index], float(scores[index])) for index in order]


class GenerationCache:
    def __init__(self, path: Path = CACHE_PATH) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._values: dict[str, str] = {}
        if path.exists():
            self._values = json.loads(path.read_text(encoding="utf-8"))

    def generate(self, llm: ChatOllama, prompt: str) -> str:
        key = hashlib.sha256(f"{LLM_MODEL}\0{prompt}".encode("utf-8")).hexdigest()
        if key not in self._values:
            message = llm.invoke(prompt)
            content = message.content
            self._values[key] = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            self.path.write_text(json.dumps(self._values, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._values[key].strip()


def build_context(retrieved: Iterable[tuple[Document, float]]) -> str:
    blocks = []
    for doc, _ in retrieved:
        metadata = doc.metadata
        header = (
            f"[Фрагмент {metadata['chunk_id']} | {metadata['source']} | "
            f"стр. {metadata['pdf_page']} | start_index={metadata.get('start_index', 'н/д')}]"
        )
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(blocks)


def format_history(history: list[dict[str, str]]) -> str:
    if not history:
        return "История отсутствует."
    return "\n".join(f"Вопрос: {item['question']}\nОтвет: {item['answer']}" for item in history[-3:])


def answer_with_context(
    llm: ChatOllama,
    cache: GenerationCache,
    question: str,
    retrieved: list[tuple[Document, float]],
    prompt_template: str = STRICT_PROMPT,
    history: list[dict[str, str]] | None = None,
) -> str:
    prompt = prompt_template.format(
        context=build_context(retrieved),
        question=question,
        history=format_history(history or []),
    )
    return cache.generate(llm, prompt)


def answer_question(
    llm: ChatOllama,
    cache: GenerationCache,
    index: DenseIndex,
    question: str,
    k: int = 3,
    prompt_template: str = STRICT_PROMPT,
) -> tuple[str, list[tuple[Document, float]]]:
    retrieved = index.search(question, k=k)
    answer = answer_with_context(llm, cache, question, retrieved, prompt_template)
    return answer, retrieved


def rewrite_query(
    llm: ChatOllama,
    cache: GenerationCache,
    question: str,
    history: list[dict[str, str]],
) -> str:
    if not history:
        return question
    prompt = REWRITE_PROMPT.format(history=format_history(history), question=question)
    rewritten = cache.generate(llm, prompt).strip().strip('"«»')
    rewritten = re.sub(r"^(?:Самостоятельный )?(?:поисковый )?запрос\s*:\s*", "", rewritten, flags=re.I)
    return rewritten if rewritten else question


class DialogueMemory:
    def __init__(self, max_exchanges: int = 3) -> None:
        self.max_exchanges = max_exchanges
        self._sessions: dict[str, list[dict[str, str]]] = defaultdict(list)

    def get(self, session_id: str) -> list[dict[str, str]]:
        return list(self._sessions[session_id][-self.max_exchanges :])

    def add(self, session_id: str, question: str, answer: str) -> None:
        self._sessions[session_id].append({"question": question, "answer": answer})
        self._sessions[session_id] = self._sessions[session_id][-self.max_exchanges :]

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


def is_sufficient(doc: Document, reference: dict) -> bool:
    return (
        doc.metadata["pdf_page"] == reference["page"]
        and comparison_text(reference["quote"]) in comparison_text(doc.page_content)
    )


def retrieval_hit(retrieved: list[tuple[Document, float]], reference: dict) -> bool:
    return any(is_sufficient(doc, reference) for doc, _ in retrieved)


def is_refusal(answer: str) -> bool:
    normalized = normalize_text(answer)
    markers = [
        "недостаточно сведений",
        "недостаточно информации",
        "нет информации",
        "нет сведений",
        "не содержит информации",
        "не содержится информация",
        "не указано в документе",
        "не указано в предоставленном контексте",
        "не указан",
        "не указана",
        "не указаны",
        "в контексте нет",
        "в документе нет",
        "не могу ответить",
    ]
    return any(marker in normalized for marker in markers)


def parse_citations(answer: str) -> list[tuple[str, int]]:
    citations = re.findall(r"\[Фрагмент\s+(\d+),\s*стр\.\s*(\d+)\]", answer)
    return [(chunk_id, int(page)) for chunk_id, page in citations]


def nearly_duplicate(first: Document, second: Document, threshold: float = 0.70) -> bool:
    if first.metadata["chunk_id"] == second.metadata["chunk_id"]:
        return False
    if first.metadata["pdf_page"] != second.metadata["pdf_page"]:
        return False
    ratio = SequenceMatcher(
        None,
        normalize_text(first.page_content),
        normalize_text(second.page_content),
    ).ratio()
    return ratio >= threshold


def has_duplicate_pair(retrieved: list[tuple[Document, float]]) -> bool:
    return any(
        nearly_duplicate(retrieved[i][0], retrieved[j][0])
        for i in range(len(retrieved))
        for j in range(i + 1, len(retrieved))
    )


def document_dict(doc: Document, score: float | None = None) -> dict:
    result = {
        "chunk_id": doc.metadata["chunk_id"],
        "source": doc.metadata["source"],
        "pdf_page": doc.metadata["pdf_page"],
        "start_index": doc.metadata.get("start_index"),
        "text": doc.page_content,
    }
    if score is not None:
        result["score"] = score
    return result


def retrieved_dicts(retrieved: list[tuple[Document, float]]) -> list[dict]:
    return [document_dict(doc, score) for doc, score in retrieved]


def reference_public(reference: dict) -> dict:
    return {
        key: value
        for key, value in reference.items()
        if key in {"id", "group", "question", "answer", "quote", "page"}
    }
