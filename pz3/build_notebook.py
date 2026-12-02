from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).parent
nb = nbf.v4.new_notebook()
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
})

cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Лабораторная работа №3. Разработка и исследование RAG-системы для PDF

Документ: методические указания к лабораторной работе №3 (`data/rag_assignment.pdf`, 12 страниц PDF).
Поиск: `OllamaEmbeddings` с мультиязычной моделью `bge-m3:latest`; генерация: `qwen2.5:1.5b`, температура 0.
Базовая конфигурация: `chunk_size=1000`, `chunk_overlap=200`, `k=3`, полный индекс.

Ноутбук последовательно выполняет все семь заданий. Полные тексты найденных фрагментов, ответы и метрики сохраняются в `results/*.json`. Оценки ответов 0–2 вынесены в `assessments.json` и присваиваются по заранее записанным эталонам после просмотра ответов; оценка поиска автоматически требует совпадения страницы и подтверждающей цитаты.
""")

code("""
from importlib.metadata import version
import json
import urllib.request
from pathlib import Path

import pandas as pd
from IPython.display import display

from rag_lab import *
from experiments import *

pd.set_option("display.max_colwidth", 120)
packages = ["langchain", "langchain-community", "langchain-ollama", "pypdf", "numpy", "pandas", "scikit-learn"]
print("Версии пакетов:")
for package in packages:
    print(f"  {package}=={version(package)}")
with urllib.request.urlopen(f"{BASE_URL}/api/tags") as response:
    tags = json.load(response)
print("Модели Ollama:")
for model in tags["models"]:
    print(f"  {model['name']}: digest={model['digest']}, size={model['size']}")
llm, embeddings = create_models()
cache = GenerationCache()
""")

md("## Базовый конвейер и эталонные вопросы")

code("""
pages = load_pages()
baseline_chunks = split_pages(pages, chunk_size=1000, chunk_overlap=200)
assert len(pages) == 12
assert len(baseline_chunks) > 5
print(f"Страниц PDF: {len(pages)}; базовых фрагментов: {len(baseline_chunks)}")
print("Пример метаданных:", baseline_chunks[0].metadata)
print("Начало извлечённого текста:", pages[2].page_content[:500])

base_reference = QUESTIONS[3]
demo_answer, demo_retrieved = answer_question(llm, cache, DenseIndex(baseline_chunks, embeddings), base_reference["question"])
print("\\nИсходный вопрос:", base_reference["question"])
print("Поисковый запрос:", base_reference["question"])
for doc, score_value in demo_retrieved:
    print(f"\\nФрагмент {doc.metadata['chunk_id']}, стр. {doc.metadata['pdf_page']}, score={score_value:.4f}:\\n{doc.page_content}")
print("\\nОтвет модели:", demo_answer)
""")

code("""
print("Эталонный банк из десяти вопросов:")
display(pd.DataFrame([reference_public(item) for item in QUESTIONS]))
print("Вопросы без ответа в документе (отсутствие проверено по полному PDF):")
display(pd.DataFrame([reference_public(item) for item in UNANSWERABLE]))
""")

md("""
## Задание 1. Полнота поискового индекса

Сравниваются первые пять фрагментов и полный индекс. Разбиение, модель эмбеддингов, вопросы, `k=3` и промпт одинаковы. Первые три вопроса относятся к началу, остальные — к разделам за пределами первых пяти фрагментов.
""")

code("""
task1 = run_task1(pages, llm, embeddings, cache)
display(pd.DataFrame(task1["summary"]))
for row in task1["rows"]:
    print(f"\\n{row['reference']['id']}. {row['reference']['question']}")
    for label in ["short", "full"]:
        result = row[label]
        sources = [(item["chunk_id"], item["pdf_page"]) for item in result["retrieved"]]
        print(f"{label}: hit={result['hit']}, score={result['llm_score']}, sources={sources}")
        print("Ответ:", result["answer"])
""")

md("""
## Задание 2. Размер фрагментов

Для каждого варианта заново создаются фрагменты и индекс. Меняется только `chunk_size`; `chunk_overlap=10`, `k=3` и банк из десяти вопросов фиксированы.
""")

code("""
task2 = run_task2(pages, embeddings)
display(pd.DataFrame(task2["summary"]))
comparison = []
for reference in QUESTIONS:
    row = {"question": reference["question"]}
    for size in [500, 1000, 2000]:
        result = next(item for item in task2["rows"] if item["chunk_size"] == size and item["reference"]["id"] == reference["id"])
        row[str(size)] = result["hit"]
    comparison.append(row)
display(pd.DataFrame(comparison))
for size in [500, 1000, 2000]:
    example = next(item for item in task2["rows"] if item["chunk_size"] == size and item["reference"]["id"] == "Q8")
    print(f"\\nРазмер {size}, Q8, hit={example['hit']}:")
    for item in example["retrieved"]:
        print(f"Фрагмент {item['chunk_id']}, стр. {item['pdf_page']}: {item['text'][:500]}")
""")

md("""
## Задание 3. Перекрытие фрагментов

Пять вопросов выбраны по близости эталонной цитаты к границе при `chunk_size=1000`, `overlap=0`; набор затем фиксируется. Почти одинаковыми считаются разные фрагменты одной страницы с `SequenceMatcher(normalize_text(a), normalize_text(b)) >= 0.70`.
""")

code("""
task3 = run_task3(pages, embeddings)
display(pd.DataFrame(task3["summary"]))
selected_ids = sorted({row["reference"]["id"] for row in task3["rows"]})
print("Выбранные вопросы:", selected_ids)
for reference_id in selected_ids:
    variants = [row for row in task3["rows"] if row["reference"]["id"] == reference_id]
    print(f"\\n{reference_id}. {variants[0]['reference']['question']}")
    for row in variants:
        print(f"overlap={row['overlap']}, hit={row['hit']}, duplicates={row['duplicate_pair']}, sources={[(x['chunk_id'], x['pdf_page']) for x in row['retrieved']]}")
""")

md("""
## Задание 4. Векторный поиск и бинарный мешок слов

Оба метода используют одни и те же базовые фрагменты и `k=3`. Словарь мешка слов обучается только на фрагментах документа. Нулевой вектор запроса возвращает отсутствие лексических совпадений, а не произвольную выдачу.
""")

code("""
task4 = run_task4(pages, embeddings, baseline_chunks)
display(pd.DataFrame(task4["summary"]))
for row in task4["rows"]:
    print(f"\\n{row['reference']['id']}: {row['reference']['question']}")
    for method in ["bow", "dense"]:
        result = row[method]
        print(f"{method}: hit={result['hit']}, zero={result['zero_lexical_vector']}, sources={[(x['chunk_id'], x['pdf_page'], round(x['score'], 4)) for x in result['retrieved']]}")
""")

md("""
## Задание 5. Проверяемые ссылки на источники

В контекст перед каждым фрагментом передаются идентификатор, имя PDF, порядковый номер страницы PDF и `start_index` относительно текста этой страницы. Ссылки проверяются по фактически переданным фрагментам и эталонной цитате.
""")

code("""
full_index = DenseIndex(baseline_chunks, embeddings)
task5 = run_task5(llm, cache, full_index)
validation = []
for row in task5["rows"]:
    print(f"\\n{row['reference']['id']}. {row['reference']['question']}\\n{row['answer']}")
    validation.append({
        "question": row["reference"]["id"],
        "citation_exists": row["citation_exists"],
        "claim_supported": row["claim_supported"],
        "page_correct": row["page_correct"],
    })
display(pd.DataFrame(validation))
""")

md("""
## Задание 6. Отсутствие ответа в документе

Пять отвечаемых и пять тематически близких неотвечаемых вопросов. Для обоих промптов используются заранее извлечённые одни и те же фрагменты, одинаковые модель и параметры. Корректный отказ определяется по явному сообщению об отсутствии сведений; ответы на отвечаемые вопросы оцениваются по шкале 0–2.
""")

code("""
task6 = run_task6(llm, cache, full_index)
print("ИСХОДНЫЙ ПРОМПТ:\\n", task6["original_prompt"])
print("СТРОГИЙ ПРОМПТ:\\n", task6["strict_prompt"])
display(pd.DataFrame(task6["summary"]))
for row in task6["rows"]:
    print(f"\\n{row['reference']['id']}: {row['reference']['question']}")
    for prompt_name in ["original", "strict"]:
        result = row[prompt_name]
        print(f"{prompt_name}: {result['answer']}")
        print(f"score={result['llm_score']}, correct_refusal={result['correct_refusal']}")
""")

md("""
## Задание 7. Поддержка уточняющих вопросов

Вариант А передаёт историю только в генерацию и ищет по последней реплике. Вариант Б сначала формирует самостоятельный запрос. Сессии независимы, хранятся не более трёх последних завершённых обменов, история не считается источником фактов.
""")

code("""
task7 = run_task7(llm, cache, full_index)
print("Проверки памяти:", task7["memory_checks"])
for row in task7["rows"]:
    if row["followup"]:
        print(f"\\n{row['dialogue']}/{row['step']} ({row['variant']}): {row['original_question']}")
        print("Запрос для поиска:", row["search_query"])
        print("Нужный фрагмент найден:", row["hit"])
        print("Источники:", [(x["chunk_id"], x["pdf_page"]) for x in row["retrieved"]])
        print("Ответ:", row["answer"], "Оценка:", row["llm_score"])
summary7 = [{
    "variant": variant,
    "followup_hits": sum(row["hit"] for row in task7["rows"] if row["variant"] == variant and row["followup"]),
    "followups": sum(1 for row in task7["rows"] if row["variant"] == variant and row["followup"]),
} for variant in ["A", "B"]]
display(pd.DataFrame(summary7))
""")

md("## Сохранение полного набора результатов")

code("""
all_results = {
    "questions": [reference_public(item) for item in QUESTIONS],
    "unanswerable": [reference_public(item) for item in UNANSWERABLE],
    "task1": task1,
    "task2": task2,
    "task3": task3,
    "task4": task4,
    "task5": task5,
    "task6": task6,
    "task7": task7,
}
save_result("all_results", all_results)
print("Результаты сохранены в", RESULTS_DIR.resolve())
print("Выполнены задания:", ", ".join(f"{i}" for i in range(1, 8)))
""")

nb.cells = cells
nbf.write(nb, ROOT / "lab3.ipynb")
print(f"Created {ROOT / 'lab3.ipynb'} with {len(cells)} cells")
