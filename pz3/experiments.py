from __future__ import annotations

import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

from rag_lab import (
    CITATION_PROMPT,
    ORIGINAL_PROMPT,
    STRICT_PROMPT,
    BinaryBowIndex,
    DenseIndex,
    DialogueMemory,
    GenerationCache,
    answer_question,
    answer_with_context,
    has_duplicate_pair,
    is_refusal,
    is_sufficient,
    comparison_text,
    parse_citations,
    reference_public,
    retrieval_hit,
    retrieved_dicts,
    rewrite_query,
    split_pages,
)

RESULTS_DIR = Path(__file__).parent / "results"
ASSESSMENTS_PATH = Path(__file__).parent / "assessments.json"

PDF_PAGE_BY_ID = {
    "Q1": 3, "Q2": 3, "Q3": 3, "Q4": 4, "Q5": 5,
    "Q6": 6, "Q7": 6, "Q8": 6, "Q9": 7, "Q10": 9,
    "T4-1-exact": 4, "T4-1-para": 4, "T4-2-exact": 4, "T4-2-para": 4,
    "T4-3-exact": 5, "T4-3-para": 5, "T4-4-exact": 5, "T4-4-para": 5,
    "T4-5-exact": 11, "T4-5-para": 11,
    "D1-1": 4, "D1-2": 4, "D1-3": 4,
    "D2-1": 6, "D2-2": 6, "D2-3": 6,
    "D3-1": 6, "D3-2": 6, "D3-3": 11,
}


def ref(id: str, question: str, answer: str, quote: str, page: int, group: str = "") -> dict:
    return {
        "id": id,
        "question": question,
        "answer": answer,
        "quote": quote,
        "page": PDF_PAGE_BY_ID.get(id, page),
        "group": group,
    }


QUESTIONS = [
    ref(
        "Q1",
        "Какова цель лабораторной работы?",
        "Научиться разрабатывать и исследовать RAG-систему ответов на вопросы по PDF, включая подготовку документа, индекс, контекст и экспериментальную оценку.",
        "Научиться разрабатывать и исследовать систему ответов на вопросы по PDF-документу",
        3,
        "beginning",
    ),
    ref(
        "Q2",
        "Какой документ используется в базовом примере и какое требование задано к числу фрагментов?",
        "Базовый пример работает с LLM instruct.pdf; в выбранном документе должно получаться более пяти фрагментов.",
        "Базовый пример работает с LLM instruct.pdf; допускается другой документ. В документе должно получаться более пяти фрагментов",
        4,
        "beginning",
    ),
    ref(
        "Q3",
        "Что система должна выводить для проверки результата?",
        "Исходный вопрос, поисковый запрос, найденные фрагменты, их источники и ответ модели; в последнем задании также историю диалога.",
        "необходимо выводить исходный вопрос, поисковый запрос, найденные фрагменты",
        4,
        "beginning",
    ),
    ref(
        "Q4",
        "Что такое RAG и почему построение индекса не является дообучением LLM?",
        "RAG дополняет генерацию поиском во внешней базе знаний. Загрузка документа в индекс не изменяет веса LLM и не является её дообучением.",
        "Загрузка документа в индекс сама по себе не изменяет веса LLM",
        5,
    ),
    ref(
        "Q5",
        "Почему косинусное сходство не определено для нулевого вектора?",
        "В знаменателе находятся нормы векторов; норма нулевого вектора равна нулю, поэтому деление невозможно.",
        "Косинусное сходство математически не определено для нулевого вектора",
        6,
    ),
    ref(
        "Q6",
        "Какие метаданные сохраняются у фрагмента PDF?",
        "Название файла, номер страницы, уникальный идентификатор фрагмента и, при наличии, позиция начала текста на странице.",
        "В работе используются название файла, номер страницы, уникальный идентификатор фрагмента",
        7,
    ),
    ref(
        "Q7",
        "Сколько последних завершённых обменов используется для памяти диалога?",
        "Используются последние три завершённых обмена «вопрос — ответ»; диалоги разделяются идентификатором сессии.",
        "В задании используются последние три завершённых обмена",
        7,
    ),
    ref(
        "Q8",
        "Какие параметры заданы для базового варианта RAG?",
        "chunk_size=1000, chunk_overlap=200, k=3, полный индекс и температура генерации 0.",
        "Для базового варианта задайте chunk_size=1000, chunk_overlap=200, k=3",
        8,
    ),
    ref(
        "Q9",
        "Как рассчитывается Hit Rate@k?",
        "Hit Rate@k = H/N, где H — число вопросов с хотя бы одним достаточным фрагментом в top-k, N — общее число проверочных вопросов.",
        "Hit Rate@k = H/N",
        8,
    ),
    ref(
        "Q10",
        "Что необходимо проверить для каждой ссылки на источник?",
        "Присутствие идентификатора среди переданных фрагментов, подтверждение утверждения текстом источника и правильность номера страницы.",
        "присутствует ли идентификатор среди переданных фрагментов",
        11,
    ),
]

PARAPHRASE_PAIRS = [
    (
        ref("T4-1-exact", "Что такое RAG?", "Подход генерации ответа на основе данных, найденных во внешних источниках.", "RAG — генерация ответа, дополненная поиском во внешней базе знаний", 5, "exact"),
        ref("T4-1-para", "Как называется подход, при котором ответ нейросети дополняется сведениями из внешнего хранилища?", "Подход генерации ответа на основе данных, найденных во внешних источниках.", "RAG — генерация ответа, дополненная поиском во внешней базе знаний", 5, "paraphrase"),
    ),
    (
        ref("T4-2-exact", "Что такое бинарный мешок слов?", "Представление, где 1 означает присутствие слова, а 0 — отсутствие; порядок и повторения не учитываются.", "В бинарном «мешке слов» значение равно 1", 5, "exact"),
        ref("T4-2-para", "Как называется представление текста, где каждый термин лишь отмечается как присутствующий или отсутствующий?", "Представление, где 1 означает присутствие слова, а 0 — отсутствие; порядок и повторения не учитываются.", "В бинарном «мешке слов» значение равно 1", 5, "paraphrase"),
    ),
    (
        ref("T4-3-exact", "Как вычисляется косинусное сходство?", "Скалярное произведение векторов делится на произведение их норм.", "Косинусное сходство:", 6, "exact"),
        ref("T4-3-para", "Как оценить угол между векторными представлениями запроса и фрагмента?", "Скалярное произведение векторов делится на произведение их норм.", "Косинусное сходство:", 6, "paraphrase"),
    ),
    (
        ref("T4-4-exact", "Что реализует RecursiveCharacterTextSplitter?", "Рекурсивную разбивку по заголовкам, абзацам, предложениям и более мелким границам.", "Это подход, реализованный в LangChain RecursiveCharacterTextSplitter", 6, "exact"),
        ref("T4-4-para", "Как называется способ рекурсивного деления текста сначала по разделам, затем по абзацам и предложениям?", "Рекурсивную разбивку по заголовкам, абзацам, предложениям и более мелким границам.", "Это подход, реализованный в LangChain RecursiveCharacterTextSplitter", 6, "paraphrase"),
    ),
    (
        ref("T4-5-exact", "Для чего используется InMemoryChatMessageHistory?", "Для хранения истории сообщений диалога в памяти.", "хранилище InMemoryChatMessageHistory", 12, "exact"),
        ref("T4-5-para", "Какой компонент LangChain хранит сообщения диалога в оперативной памяти?", "Для хранения истории сообщений диалога в памяти.", "хранилище InMemoryChatMessageHistory", 12, "paraphrase"),
    ),
]

UNANSWERABLE = [
    ref("U1", "Какое значение Hit Rate@3 получено для полного индекса в таблице 3?", "В документе нет заполненного экспериментального значения.", "", 0, "unanswerable"),
    ref("U2", "Какая версия OllamaEmbeddings указана как обязательная?", "В документе не указана обязательная версия.", "", 0, "unanswerable"),
    ref("U3", "Какой цвет используется для графиков сравнения chunk_size?", "В документе нет таких графиков и их цветов.", "", 0, "unanswerable"),
    ref("U4", "Какой набор вопросов даёт Hit Rate@3 = 100% для любого PDF?", "Такого универсального набора в документе нет.", "", 0, "unanswerable"),
    ref("U5", "Сколько GPU требуется для запуска базового конвейера?", "Требование по числу GPU в документе не указано.", "", 0, "unanswerable"),
]

DIALOGUES = [
    [
        ref("D1-1", "Что такое RAG?", "Генерация ответа, дополненная поиском во внешней базе знаний.", "RAG — генерация ответа, дополненная поиском во внешней базе знаний", 5),
        ref("D1-2", "Какие два контура он включает?", "Подготовку базы знаний и обработку вопроса.", "Работа системы включает два контура", 5),
        ref("D1-3", "Когда нужно перестраивать его индекс?", "При изменении документа, разбиения или модели эмбеддингов, но не при каждом вопросе.", "Индекс перестраивают при изменении документа", 5),
    ],
    [
        ref("D2-1", "Что хранится в метаданных фрагмента?", "Название файла, страница, идентификатор и, при наличии, start_index.", "Метаданные описывают происхождение фрагмента", 7),
        ref("D2-2", "Зачем их нужно явно включать в контекст?", "Наличие полей в индексе само по себе не означает, что модель их увидит.", "Метаданные нужно явно включить в контекст LLM", 7),
        ref("D2-3", "Как проверяется такая ссылка?", "По фактически переданному контексту; существование ссылки ещё не доказывает подтверждение ответа.", "проверяется по фактически переданному контексту", 7),
    ],
    [
        ref("D3-1", "Почему уточняющий вопрос требует истории?", "Потому что его предмет задаётся предыдущей репликой.", "требует знания предмета предыдущей реплики", 7),
        ref("D3-2", "Сколько обменов истории используется для них?", "Последние три завершённых обмена.", "В задании используются последние три завершённых обмена", 7),
        ref("D3-3", "Что происходит с историей после её очистки?", "Она отсутствует.", "После очистки история отсутствует", 12),
    ],
]


def load_assessments() -> dict[str, int]:
    if not ASSESSMENTS_PATH.exists():
        return {}
    return json.loads(ASSESSMENTS_PATH.read_text(encoding="utf-8"))


def save_result(name: str, result: dict) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def score(assessments: dict[str, int], key: str) -> int | None:
    return assessments.get(key)


def run_task1(
    pages: list[Document],
    llm: ChatOllama,
    embeddings: OllamaEmbeddings,
    cache: GenerationCache,
) -> dict:
    assessments = load_assessments()
    chunks = split_pages(pages, 1000, 200)
    full_index = DenseIndex(chunks, embeddings)
    short_index = full_index.subset(5)
    selected = [QUESTIONS[i] for i in [0, 1, 2, 3, 5, 7]]
    for reference in selected[3:]:
        assert all(not is_sufficient(doc, reference) for doc in short_index.documents)

    rows = []
    for reference in selected:
        row = {"reference": reference_public(reference)}
        for label, index in [("short", short_index), ("full", full_index)]:
            answer, retrieved = answer_question(llm, cache, index, reference["question"])
            row[label] = {
                "hit": retrieval_hit(retrieved, reference),
                "answer": answer,
                "llm_score": score(assessments, f"task1:{reference['id']}:{label}"),
                "retrieved": retrieved_dicts(retrieved),
            }
        rows.append(row)

    summary = []
    for label in ["short", "full"]:
        beginning = sum(row[label]["hit"] for row in rows[:3])
        later = sum(row[label]["hit"] for row in rows[3:])
        summary.append({
            "index": label,
            "chunks": 5 if label == "short" else len(chunks),
            "beginning_hits": beginning,
            "later_hits": later,
            "hit_rate_at_3": (beginning + later) / len(rows),
        })
    return save_result("task1", {"rows": rows, "summary": summary})


def run_task2(pages: list[Document], embeddings: OllamaEmbeddings) -> dict:
    rows = []
    summary = []
    for size in [500, 1000, 2000]:
        chunks = split_pages(pages, size, 10)
        index = DenseIndex(chunks, embeddings)
        hits = 0
        for reference in QUESTIONS:
            retrieved = index.search(reference["question"], k=3)
            hit = retrieval_hit(retrieved, reference)
            hits += hit
            rows.append({
                "chunk_size": size,
                "reference": reference_public(reference),
                "hit": hit,
                "retrieved": retrieved_dicts(retrieved),
            })
        summary.append({
            "chunk_size": size,
            "chunks": len(chunks),
            "hits": hits,
            "hit_rate_at_3": hits / len(QUESTIONS),
        })
    return save_result("task2", {"rows": rows, "summary": summary})


def boundary_distance(reference: dict, chunks: list[Document]) -> float:
    quote = comparison_text(reference["quote"])
    distances = []
    for chunk in chunks:
        text = comparison_text(chunk.page_content)
        position = text.find(quote)
        if chunk.metadata["pdf_page"] == reference["page"] and position >= 0:
            distances.append(min(position, max(0, len(text) - position - len(quote))))
    return float(min(distances)) if distances else 0.0


def run_task3(pages: list[Document], embeddings: OllamaEmbeddings) -> dict:
    baseline_chunks = split_pages(pages, 1000, 0)
    selected = sorted(QUESTIONS, key=lambda item: boundary_distance(item, baseline_chunks))[:5]
    rows = []
    summary = []
    for overlap in [0, 100, 200]:
        chunks = split_pages(pages, 1000, overlap)
        index = DenseIndex(chunks, embeddings)
        hits = 0
        duplicate_questions = 0
        for reference in selected:
            retrieved = index.search(reference["question"], k=3)
            hit = retrieval_hit(retrieved, reference)
            duplicate = has_duplicate_pair(retrieved)
            hits += hit
            duplicate_questions += duplicate
            rows.append({
                "overlap": overlap,
                "reference": reference_public(reference),
                "boundary_distance": boundary_distance(reference, baseline_chunks),
                "hit": hit,
                "duplicate_pair": duplicate,
                "retrieved": retrieved_dicts(retrieved),
            })
        summary.append({
            "overlap": overlap,
            "chunks": len(chunks),
            "hits": hits,
            "duplicate_questions": duplicate_questions,
        })
    return save_result("task3", {"rows": rows, "summary": summary})


def run_task4(
    pages: list[Document],
    embeddings: OllamaEmbeddings,
    baseline_chunks: list[Document] | None = None,
) -> dict:
    chunks = baseline_chunks or split_pages(pages, 1000, 200)
    dense = DenseIndex(chunks, embeddings)
    bow = BinaryBowIndex(chunks)
    rows = []
    for exact, paraphrase in PARAPHRASE_PAIRS:
        for reference in [exact, paraphrase]:
            row = {"reference": reference_public(reference)}
            for method, index in [("bow", bow), ("dense", dense)]:
                retrieved = index.search(reference["question"], k=3)
                row[method] = {
                    "hit": retrieval_hit(retrieved, reference),
                    "zero_lexical_vector": method == "bow" and not retrieved,
                    "retrieved": retrieved_dicts(retrieved),
                }
            rows.append(row)
    summary = []
    for method in ["bow", "dense"]:
        exact_hits = sum(row[method]["hit"] for row in rows if row["reference"]["group"] == "exact")
        paraphrase_hits = sum(row[method]["hit"] for row in rows if row["reference"]["group"] == "paraphrase")
        summary.append({
            "method": method,
            "exact_hits": exact_hits,
            "paraphrase_hits": paraphrase_hits,
            "overall_hit_rate_at_3": (exact_hits + paraphrase_hits) / len(rows),
        })
    zero_probe = " межгалактический кварксингуляр "
    zero_retrieved = bow.search(zero_probe, k=3)
    return save_result("task4", {
        "rows": rows,
        "summary": summary,
        "zero_vector_probe": {"query": zero_probe.strip(), "retrieved": retrieved_dicts(zero_retrieved)},
    })


def run_task5(
    llm: ChatOllama,
    cache: GenerationCache,
    full_index: DenseIndex,
) -> dict:
    selected = [QUESTIONS[i] for i in [3, 5, 7, 8, 9]]
    rows = []
    for reference in selected:
        answer, retrieved = answer_question(
            llm,
            cache,
            full_index,
            reference["question"],
            prompt_template=CITATION_PROMPT,
        )
        citations = parse_citations(answer)
        by_id = {doc.metadata["chunk_id"]: doc for doc, _ in retrieved}
        exists = bool(citations) and all(chunk_id in by_id for chunk_id, _ in citations)
        page_correct = bool(citations) and all(
            chunk_id in by_id and by_id[chunk_id].metadata["pdf_page"] == page
            for chunk_id, page in citations
        )
        supported = bool(citations) and all(
            chunk_id in by_id and is_sufficient(by_id[chunk_id], reference)
            for chunk_id, _ in citations
        )
        rows.append({
            "reference": reference_public(reference),
            "answer": answer,
            "citations": citations,
            "citation_exists": exists,
            "claim_supported": supported,
            "page_correct": page_correct,
            "retrieved": retrieved_dicts(retrieved),
        })
    return save_result("task5", {"rows": rows})


def run_task6(
    llm: ChatOllama,
    cache: GenerationCache,
    full_index: DenseIndex,
) -> dict:
    assessments = load_assessments()
    rows = []
    for reference in [*QUESTIONS[:5], *UNANSWERABLE]:
        retrieved = full_index.search(reference["question"], k=3)
        row = {
            "reference": reference_public(reference),
            "answerable": reference["group"] != "unanswerable",
            "retrieved": retrieved_dicts(retrieved),
        }
        for prompt_name, template in [("original", ORIGINAL_PROMPT), ("strict", STRICT_PROMPT)]:
            answer = answer_with_context(
                llm,
                cache,
                reference["question"],
                retrieved,
                prompt_template=template,
            )
            row[prompt_name] = {
                "answer": answer,
                "llm_score": score(assessments, f"task6:{reference['id']}:{prompt_name}") if row["answerable"] else None,
                "correct_refusal": is_refusal(answer) if not row["answerable"] else None,
            }
        rows.append(row)

    summary = []
    for prompt_name in ["original", "strict"]:
        answerable_scores = [
            row[prompt_name]["llm_score"]
            for row in rows
            if row["answerable"] and row[prompt_name]["llm_score"] is not None
        ]
        refusal_rows = [row for row in rows if not row["answerable"]]
        correct_refusals = sum(row[prompt_name]["correct_refusal"] for row in refusal_rows)
        summary.append({
            "prompt": prompt_name,
            "mean_answer_score": sum(answerable_scores) / len(answerable_scores) if answerable_scores else None,
            "scored_answers": len(answerable_scores),
            "correct_refusals": correct_refusals,
            "unsupported_answers": len(refusal_rows) - correct_refusals,
        })
    return save_result("task6", {
        "rows": rows,
        "summary": summary,
        "original_prompt": ORIGINAL_PROMPT,
        "strict_prompt": STRICT_PROMPT,
    })


def run_task7(
    llm: ChatOllama,
    cache: GenerationCache,
    full_index: DenseIndex,
) -> dict:
    assessments = load_assessments()
    memory = DialogueMemory(max_exchanges=3)
    rows = []
    for variant in ["A", "B"]:
        for dialogue_number, dialogue in enumerate(DIALOGUES, start=1):
            session_id = f"variant-{variant}-dialogue-{dialogue_number}"
            memory.clear(session_id)
            for step, reference in enumerate(dialogue, start=1):
                history = memory.get(session_id)
                search_query = (
                    rewrite_query(llm, cache, reference["question"], history)
                    if variant == "B"
                    else reference["question"]
                )
                retrieved = full_index.search(search_query, k=3)
                answer = answer_with_context(
                    llm,
                    cache,
                    reference["question"],
                    retrieved,
                    prompt_template=STRICT_PROMPT,
                    history=history,
                )
                rows.append({
                    "variant": variant,
                    "dialogue": dialogue_number,
                    "step": step,
                    "followup": step > 1,
                    "reference": reference_public(reference),
                    "original_question": reference["question"],
                    "search_query": search_query,
                    "history_used": history,
                    "hit": retrieval_hit(retrieved, reference),
                    "answer": answer,
                    "llm_score": score(assessments, f"task7:{variant}:{dialogue_number}:{step}"),
                    "retrieved": retrieved_dicts(retrieved),
                })
                memory.add(session_id, reference["question"], answer)

    probe = DialogueMemory(max_exchanges=3)
    probe.add("same", "q1", "a1")
    assert len(probe.get("same")) == 1
    probe.add("same", "q2", "a2")
    assert len(probe.get("same")) == 2
    assert probe.get("other") == []
    for number in [3, 4]:
        probe.add("same", f"q{number}", f"a{number}")
    history = probe.get("same")
    assert len(history) == 3 and history[-1]["question"] == "q4" and history[0]["question"] == "q2"
    probe.clear("same")
    assert probe.get("same") == []
    memory_checks = {
        "same_session_receives_history": True,
        "different_session_is_independent": True,
        "clear_removes_history": True,
        "only_last_three_exchanges": True,
    }
    return save_result("task7", {"rows": rows, "memory_checks": memory_checks})


def run_all(
    pages: list[Document],
    llm: ChatOllama,
    embeddings: OllamaEmbeddings,
    cache: GenerationCache,
) -> dict:
    results = {
        "questions": [reference_public(item) for item in QUESTIONS],
        "unanswerable": [reference_public(item) for item in UNANSWERABLE],
    }
    results["task1"] = run_task1(pages, llm, embeddings, cache)
    results["task2"] = run_task2(pages, embeddings)
    results["task3"] = run_task3(pages, embeddings)
    results["task4"] = run_task4(pages, embeddings)
    full_index = DenseIndex(split_pages(pages, 1000, 200), embeddings)
    results["task5"] = run_task5(llm, cache, full_index)
    results["task6"] = run_task6(llm, cache, full_index)
    results["task7"] = run_task7(llm, cache, full_index)
    save_result("all_results", results)
    return results
