from __future__ import annotations

import json
import urllib.request
from importlib.metadata import version
from pathlib import Path

from rag_lab import is_refusal, comparison_text

ROOT = Path(__file__).parent
REPORT_DIR = ROOT.parent.parent / "pz3"
RESULTS = json.loads((ROOT / "results" / "all_results.json").read_text(encoding="utf-8"))


def tex(value: object) -> str:
    text = " ".join(str(value).split()).replace("**", "")
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def yes_no(value: object) -> str:
    return "Да" if value else "Нет"


def percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def sources(retrieved: list[dict]) -> str:
    return ", ".join(f"№{item['chunk_id']}, стр. {item['pdf_page']}" for item in retrieved) or "нет"


def excerpt(text: str, length: int = 420) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= length else compact[:length].rstrip() + "…"


def table(headers: list[str], rows: list[list[object]], spec: str, caption: str) -> str:
    output = [
        "\\begin{table}[H]",
        "\\centering",
        f"\\caption{{{caption}}}",
        "\\small",
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{tex(item)}}}" for item in headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        output.append(" & ".join(tex(item) for item in row) + " \\\\")
    output.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(output)


def longtable(headers: list[str], rows: list[list[object]], spec: str, caption: str) -> str:
    output = [
        "\\begingroup",
        "\\small",
        f"\\begin{{longtable}}{{{spec}}}",
        f"\\caption{{{caption}}} \\\\",
        "\\toprule",
        " & ".join(f"\\textbf{{{tex(item)}}}" for item in headers) + " \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        " & ".join(f"\\textbf{{{tex(item)}}}" for item in headers) + " \\\\",
        "\\midrule",
        "\\endhead",
    ]
    for row in rows:
        output.append(" & ".join(tex(item) for item in row) + " \\\\")
    output.extend(["\\bottomrule", "\\end{longtable}", "\\endgroup"])
    return "\n".join(output)


out: list[str] = []
add = out.append

add("\\section{Программная среда и эталонные данные}")
packages = ["langchain", "langchain-community", "langchain-ollama", "pypdf", "numpy", "pandas", "scikit-learn"]
package_rows = [[package, version(package)] for package in packages]
with urllib.request.urlopen("http://127.0.0.1:11434/api/tags") as response:
    models = json.load(response)["models"]
used_models = {"qwen2.5:1.5b", "bge-m3:latest"}
models = [model for model in models if model["name"] in used_models]
model_rows = [[model["name"], model["digest"][:12], f"{model['size'] / 1024**2:.0f} МиБ"] for model in models]
add(table(["Пакет", "Версия"], package_rows, "ll", "Версии основных пакетов"))
add(table(["Модель Ollama", "Digest", "Размер"], model_rows, "llr", "Использованные локальные модели"))
add("Для генерации использована модель \\texttt{qwen2.5:1.5b} с температурой 0 и ограничением 180 токенов; для эмбеддингов — мультиязычная \\texttt{bge-m3:latest}. Полный базовый индекс и все эксперименты выполнены локально через Ollama.")

reference_rows = [
    [item["id"], item["question"], item["answer"], item["quote"], item["page"]]
    for item in RESULTS["questions"]
]
add(longtable(
    ["ID", "Вопрос", "Эталонный ответ", "Подтверждающая цитата", "Стр. PDF"],
    reference_rows,
    "p{0.7cm}p{3.4cm}p{4.2cm}p{5.3cm}p{1.0cm}",
    "Эталонные вопросы, ответы, цитаты и страницы",
))
add("Вопросы без ответа проверены по полному тексту PDF: " + "; ".join(f"\\textbf{{{tex(item['id'])}}} — {tex(item['question'])}" for item in RESULTS["unanswerable"]) + ".")

add("\\section{Задание 1. Полнота поискового индекса}")
task = RESULTS["task1"]
labels = {"short": "Первые 5", "full": "Полный"}
summary_rows = []
for row in task["summary"]:
    summary_rows.append([
        labels[row["index"]], row["chunks"], f"{row['beginning_hits']}/3", f"{row['later_hits']}/3", percent(row["hit_rate_at_3"]),
    ])
add(table(["Индекс", "Фрагментов", "Начало", "Далее", "Hit Rate@3"], summary_rows, "lrrrr", "Сравнение полного и сокращённого индекса"))
failures = [row for row in task["rows"] if not row["short"]["hit"] and row["full"]["hit"]]
if failures:
    add("Сокращённый индекс не содержит сведений для второй группы вопросов. Два характерных результата:")
    for row in failures[:2]:
        add(f"\\textbf{{{tex(row['reference']['id'])}. {tex(row['reference']['question'])}}} Сокращённый индекс: источники {tex(sources(row['short']['retrieved']))}, ответ: «{tex(row['short']['answer'])}». Полный индекс: источники {tex(sources(row['full']['retrieved']))}, ответ: «{tex(row['full']['answer'])}».")
    add("Это ошибки этапа подготовки данных, а не генерации: нужный текст физически отсутствует в сокращённом индексе. Изменение промпта не может вернуть его в \\texttt{retrieved\\_context}, поскольку промпт применяется только после завершения поиска.")
else:
    add("Ошибок второй группы при сокращённом индексе не обнаружено; состав вопросов и границы первых пяти фрагментов проверены отдельными утверждениями в ноутбуке.")
score_rows = []
for row in task["rows"]:
    score_rows.append([row["reference"]["id"], row["short"]["llm_score"], row["full"]["llm_score"], yes_no(row["short"]["hit"]), yes_no(row["full"]["hit"])])
add(table(["Вопрос", "Балл, первые 5", "Балл, полный", "Поиск, первые 5", "Поиск, полный"], score_rows, "lcccc", "Оценки ответов и успешность поиска в задании 1"))

add("\\section{Задание 2. Размер фрагментов}")
task = RESULTS["task2"]
summary = task["summary"]
add(table(
    ["Размер, символов", "Число фрагментов", "Успешных из 10", "Hit Rate@3"],
    [[row["chunk_size"], row["chunks"], row["hits"], percent(row["hit_rate_at_3"])] for row in summary],
    "rrrr",
    "Влияние размера фрагментов",
))
max_hits = max(row["hits"] for row in summary)
best = [row["chunk_size"] for row in summary if row["hits"] == max_hits]
if len(best) > 1:
    add(f"По метрике варианты {tex(', '.join(map(str, best)))} показали равный максимум ({max_hits}/10); объявлять один из них лучшим только по Hit Rate нельзя. Для дальнейшей работы сохранён базовый размер 1000 символов как компромисс между самодостаточностью и шумом, а не как статистически доказанный оптимум.")
else:
    add(f"Наибольший результат получен при размере {best[0]} символов: {max_hits}/10. Этот размер выбран для исследованного документа и фиксированного банка вопросов.")
small_lost = None
large_lost = None
for reference in RESULTS["questions"]:
    variants = {row["chunk_size"]: row for row in task["rows"] if row["reference"]["id"] == reference["id"]}
    if not variants[500]["hit"] and (variants[1000]["hit"] or variants[2000]["hit"]) and small_lost is None:
        small_lost = variants
    if variants[500]["hit"] and not variants[2000]["hit"] and large_lost is None:
        large_lost = variants
if small_lost:
    add(f"Пример потери контекста при 500 символах — {tex(small_lost[500]['reference']['id'])}: поиск не дал достаточного фрагмента, тогда как вариант 1000/2000 смог найти эталонную цитату. Это демонстрирует зависимость результата от границ разбиения.")
else:
    add("В выбранном банке не обнаружено вопроса, для которого размер 500 проиграл бы большему размеру из-за потери эталонного контекста.")
if large_lost:
    add(f"Пример избыточного контекста при 2000 символах — {tex(large_lost[2000]['reference']['id'])}: короткие фрагменты нашли ответ, а длинные не попали в top-3. Объединение нескольких тем изменило ранжирование.")
else:
    add("Отдельного случая, где размер 2000 проиграл бы размеру 500 из-за избыточного текста, в десяти вопросах не зарегистрировано.")
example = next(row for row in task["rows"] if row["chunk_size"] == 500)
add(f"Пример фрагмента размером 500 для {tex(example['reference']['id'])}: «{tex(excerpt(example['retrieved'][0]['text']))}» (источник: {tex(sources(example['retrieved'][:1]))}).")
add("Десять вопросов не дают универсального оптимума: выборка мала и отражает структуру одного PDF, выбранные темы, язык, модель эмбеддингов и $k$. Для другого документа границы разделов, плотность сведений и формулировки запросов будут иными.")

add("\\section{Задание 3. Перекрытие фрагментов}")
task = RESULTS["task3"]
add(table(
    ["Перекрытие", "Число фрагментов", "Успешных из 5", "Вопросов с повторами"],
    [[row["overlap"], row["chunks"], row["hits"], row["duplicate_questions"]] for row in task["summary"]],
    "rrrr",
    "Влияние перекрытия фрагментов",
))
add("Повтором считалась пара разных фрагментов одной страницы в top-3, для которой \\texttt{SequenceMatcher} над нормализованными текстами дал коэффициент не ниже 0{,}70. Вопросы выбраны по минимальному расстоянию эталонной цитаты до границы фрагмента при нулевом перекрытии и затем зафиксированы.")
improvement = None
for reference_id in sorted({row["reference"]["id"] for row in task["rows"]}):
    variants = {row["overlap"]: row for row in task["rows"] if row["reference"]["id"] == reference_id}
    if not variants[0]["hit"] and (variants[100]["hit"] or variants[200]["hit"]):
        improvement = variants
        break
if improvement:
    improved_overlap = 100 if improvement[100]["hit"] else 200
    add(f"Перекрытие помогло на вопросе {tex(improvement[0]['reference']['id'])}. При overlap=0 источники: {tex(sources(improvement[0]['retrieved']))}, достаточного фрагмента нет. При overlap={improved_overlap} источники: {tex(sources(improvement[improved_overlap]['retrieved']))}, эталонная цитата сохранена. Фрагмент: «{tex(excerpt(improvement[improved_overlap]['retrieved'][0]['text']))}».")
else:
    example = next(row for row in task["rows"] if row["overlap"] == 0)
    add(f"Улучшения Hit Rate от перекрытия не получено. Проверенный пример {tex(example['reference']['id'])}: при всех вариантах найденные источники содержат либо не содержат одну и ту же эталонную цитату; при overlap=0 источники — {tex(sources(example['retrieved']))}. Следовательно, дополнительные копии граничного текста не изменили достаточность top-3.")
add("Увеличение перекрытия уменьшает шаг между началами фрагментов, поэтому растут число фрагментов, объём индекса и вероятность почти одинаковых результатов. При этом полезная информация остаётся той же, а место в top-3 может заниматься дубликатами. Кроме того, использованный загрузчик разбивает страницы независимо, поэтому перекрытие не переносит текст между страницами PDF.")

add("\\section{Задание 4. Векторный поиск и мешок слов}")
task = RESULTS["task4"]
method_labels = {"bow": "Бинарный мешок слов", "dense": "Плотные эмбеддинги"}
add(table(
    ["Метод", "Точные термины из 5", "Переформулировки из 5", "Общий Hit Rate@3"],
    [[method_labels[row["method"]], row["exact_hits"], row["paraphrase_hits"], percent(row["overall_hit_rate_at_3"])] for row in task["summary"]],
    "lrrr",
    "Сравнение бинарного мешка слов и плотных эмбеддингов",
))
comparison_rows = []
for row in task["rows"]:
    comparison_rows.append([
        row["reference"]["id"], row["reference"]["group"], yes_no(row["bow"]["hit"]), yes_no(row["dense"]["hit"]),
        sources(row["bow"]["retrieved"]), sources(row["dense"]["retrieved"]),
    ])
add(longtable(["ID", "Группа", "BoW hit", "Dense hit", "Источники BoW", "Источники Dense"], comparison_rows, "p{1.3cm}p{1.7cm}p{1.0cm}p{1.1cm}p{4.5cm}p{4.5cm}", "Выдача двух методов поиска"))
differences = [row for row in task["rows"] if row["bow"]["hit"] != row["dense"]["hit"]]
if differences:
    example = differences[0]
    add(f"Пример различия — {tex(example['reference']['id'])}, «{tex(example['reference']['question'])}». BoW: hit={yes_no(example['bow']['hit'])}, {tex(sources(example['bow']['retrieved']))}; dense: hit={yes_no(example['dense']['hit'])}, {tex(sources(example['dense']['retrieved']))}.")
else:
    add("По критерию Hit Rate@3 различий между методами на фиксированных десяти запросах не обнаружено, хотя порядок и оценки источников различаются.")
add("Бинарный мешок слов извлекает только лексические совпадения и не различает частоту повторов и порядок слов. Плотные эмбеддинги способны сопоставить смысловые формулировки без общих ключевых слов, но могут ошибаться на редких обозначениях и точных терминах. Вывод ограничен полученными значениями: заранее ожидаемый победитель не задавался.")

add("\\section{Задание 5. Проверяемые ссылки на источники}")
task = RESULTS["task5"]
add("Промпт требовал ссылки строго вида [Фрагмент N, стр. P] только из заголовков фактически переданного контекста. Ниже сохранены ответы модели без замены на эталонные.")
for row in task["rows"]:
    add(f"\\textbf{{{tex(row['reference']['id'])}. {tex(row['reference']['question'])}}}\\par\nОтвет: «{tex(row['answer'])}»\\par\nПереданные источники: {tex(sources(row['retrieved']))}.\\par")
validation_rows = [[row["reference"]["id"], yes_no(row["citation_exists"]), yes_no(row["claim_supported"]), yes_no(row["page_correct"])] for row in task["rows"]]
add(table(["Вопрос", "Ссылка существует", "Утверждение подтверждено", "Страница верна"], validation_rows, "lccc", "Проверка ссылок на источники"))
add("Проверка поддержки выполнялась по эталонной цитате в цитируемом фрагменте, а не только по синтаксису ссылки. Даже существующая ссылка с верной страницей не гарантирует достоверность: модель может связать её с другим утверждением, обобщить текст или добавить неподтверждённые детали.")

add("\\section{Задание 6. Отсутствие ответа в документе}")
task = RESULTS["task6"]
add("Исходный промпт:")
add("\\begin{lstlisting}[style=plain,numbers=none]\n" + task["original_prompt"] + "\n\\end{lstlisting}")
add("Строгий промпт:")
add("\\begin{lstlisting}[style=plain,numbers=none]\n" + task["strict_prompt"] + "\n\\end{lstlisting}")
summary_rows = []
for row in task["summary"]:
    mean = "—" if row["mean_answer_score"] is None else f"{row['mean_answer_score']:.2f}"
    summary_rows.append([row["prompt"], mean, f"{row['correct_refusals']}/5", f"{row['unsupported_answers']}/5"])
add(table(["Промпт", "Средний балл, 5 с ответом", "Корректные отказы", "Неподтверждённые ответы"], summary_rows, "lccc", "Сравнение промптов при наличии и отсутствии ответа"))
hallucination = next((row for row in task["rows"] if not row["answerable"] and not row["original"]["correct_refusal"]), None)
if hallucination:
    add(f"Пример неподтверждённого ответа исходного промпта ({tex(hallucination['reference']['id'])}): «{tex(hallucination['original']['answer'])}». Строгий вариант на том же контексте: «{tex(hallucination['strict']['answer'])}».")
else:
    add("На пяти неотвечаемых вопросах исходный промпт не дал неподтверждённых ответов, поэтому пример выдуманного ответа в этом запуске отсутствует.")
unjustified = next((
    row for row in task["rows"]
    if row["answerable"]
    and row["strict"]["llm_score"] == 0
    and is_refusal(row["strict"]["answer"])
    and any(
        item["pdf_page"] == row["reference"]["page"]
        and comparison_text(row["reference"]["quote"]) in comparison_text(item["text"])
        for item in row["retrieved"]
    )
), None)
if unjustified:
    add(f"Необоснованный отказ при достаточном контексте ({tex(unjustified['reference']['id'])}): «{tex(unjustified['strict']['answer'])}». Это ошибка генерации, поскольку поиск передал эталонный фрагмент.")
else:
    add("Необоснованных отказов строгого промпта при достаточном контексте в пяти отвечаемых вопросах не зафиксировано.")
answer_rows = []
for row in task["rows"]:
    answer_rows.append([
        row["reference"]["id"], "Да" if row["answerable"] else "Нет",
        excerpt(row["original"]["answer"], 230), excerpt(row["strict"]["answer"], 230),
    ])
add(longtable(["ID", "Ответ есть", "Исходный промпт", "Строгий промпт"], answer_rows, "p{0.8cm}p{1.2cm}p{6.4cm}p{6.4cm}", "Ответы двух промптов на одинаковом контексте"))

add("\\section{Задание 7. Поддержка уточняющих вопросов}")
task = RESULTS["task7"]
add("Реализованы оба варианта. Вариант А добавляет историю только в генерацию и ищет по последней реплике. Вариант Б сначала преобразует её в самостоятельный запрос, затем выполняет тот же поиск и генерацию. Хранятся последние три завершённых обмена; сессии разделены и могут быть очищены. Программные проверки подтвердили: " + ", ".join(tex(key) for key, value in task["memory_checks"].items() if value) + ".")
for dialogue in [1, 2, 3]:
    add(f"\\subsection{{Диалог {dialogue}, вариант Б}}")
    for row in [item for item in task["rows"] if item["variant"] == "B" and item["dialogue"] == dialogue]:
        add(f"\\textbf{{Шаг {row['step']}. Исходная реплика:}} {tex(row['original_question'])}\\par\nПоисковый запрос: {tex(row['search_query'])}\\par\nНайденные источники: {tex(sources(row['retrieved']))}; нужный фрагмент: {yes_no(row['hit'])}\\par\nОтвет: «{tex(row['answer'])}»\\par")
followup_rows = []
for dialogue in [1, 2, 3]:
    for step in [2, 3]:
        for variant in ["A", "B"]:
            row = next(item for item in task["rows"] if item["variant"] == variant and item["dialogue"] == dialogue and item["step"] == step)
            followup_rows.append([f"{dialogue}/{step}", variant, row["search_query"], yes_no(row["hit"]), row["llm_score"]])
add(longtable(["Диалог/шаг", "Тип", "Запрос для поиска", "Нужный фрагмент", "Ответ 0–2"], followup_rows, "p{1.3cm}p{0.7cm}p{9.0cm}p{2.0cm}p{1.2cm}", "Анализ уточняющих вопросов"))
improvements = []
for dialogue in [1, 2, 3]:
    for step in [2, 3]:
        a = next(item for item in task["rows"] if item["variant"] == "A" and item["dialogue"] == dialogue and item["step"] == step)
        b = next(item for item in task["rows"] if item["variant"] == "B" and item["dialogue"] == dialogue and item["step"] == step)
        if not a["hit"] and b["hit"]:
            improvements.append((a, b))
if improvements:
    a, b = improvements[0]
    add(f"Улучшение поиска показано на шаге {a['dialogue']}/{a['step']}: вариант А искал «{tex(a['search_query'])}» и не нашёл нужный фрагмент; вариант Б сформировал «{tex(b['search_query'])}» и нашёл источники {tex(sources(b['retrieved']))}. Это успех преобразования запроса, а не использование истории как доказательства.")
else:
    add("На шести уточнениях преобразование не дало случая, где вариант Б исправил бы неуспешный поиск варианта А. Это отрицательный результат на выбранных диалогах: история в промпте сама по себе не меняет retrieval, а качество преобразования ограничено использованной компактной LLM.")
for variant in ["A", "B"]:
    followups = [row for row in task["rows"] if row["variant"] == variant and row["followup"]]
    add(f"Вариант {variant}: нужный фрагмент найден в {sum(row['hit'] for row in followups)}/6 уточнений, сумма оценок ответов — {sum(row['llm_score'] for row in followups)}/12. Успешный поиск не всегда приводил к правильному ответу; на шаге 1/3 вариант Б также повторил предыдущий запрос вместо преобразования нового.")

add("\\section{Анализ ошибок и вывод}")
add("Ошибки разделены по этапам. Неполный индекс относится к подготовке данных; отсутствие достаточного фрагмента при полном индексе — к поиску; неверное раскрытие местоимения — к преобразованию запроса; неправильный ответ при достаточном контексте — к генерации; несуществующий идентификатор или неверная страница — к оформлению ссылки. Наличие оценки сходства или синтаксически правильной ссылки само по себе не доказывает релевантность и достоверность.")
t1 = {row["index"]: row for row in RESULTS["task1"]["summary"]}
t2 = RESULTS["task2"]["summary"]
t3 = RESULTS["task3"]["summary"]
t4 = {row["method"]: row for row in RESULTS["task4"]["summary"]}
t6 = {row["prompt"]: row for row in RESULTS["task6"]["summary"]}
add(f"Полный индекс дал Hit Rate@3 = {tex(percent(t1['full']['hit_rate_at_3']))}, сокращённый — {tex(percent(t1['short']['hit_rate_at_3']))}. Для размеров 500/1000/2000 получены соответственно " + ", ".join(f"{row['hits']}/10" for row in t2) + " успешных поисков. Для перекрытий 0/100/200 — " + ", ".join(f"{row['hits']}/5" for row in t3) + ". BoW и dense на объединённом наборе задания 4 дали " + f"{tex(percent(t4['bow']['overall_hit_rate_at_3']))} и {tex(percent(t4['dense']['overall_hit_rate_at_3']))}." )
add("По результатам отдельных экспериментов для исследованного PDF предпочтителен размер 500 символов (9/10 против 8/10 у 1000 и 2000). Нулевое перекрытие и перекрытие 100 дали по 4/5, но вариант 0 требует меньше фрагментов и не создал повторов, поэтому он рациональнее; комбинацию 500/0 следует проверить отдельно, поскольку эксперименты намеренно не меняли два фактора одновременно. Базовая конфигурация 1000/200 сохранена в ноутбуке как единая контрольная точка. Строгий промпт предпочтительнее исходного по числу корректных отказов: " + f"{t6['strict']['correct_refusals']}/5 против {t6['original']['correct_refusals']}/5, хотя его средний балл на отвечаемых вопросах ниже (1,20 против 1,40). Для уточнений вариант Б улучшил поиск, но не гарантирует правильную генерацию.")
add("Все семь заданий выполнены в ноутбуке; полные тексты найденных фрагментов и ответов сохранены. Результаты относятся к выбранному PDF, банку вопросов и компактной локальной LLM и не должны переноситься на другие документы без повторного эксперимента.")

REPORT_DIR.mkdir(parents=True, exist_ok=True)
(REPORT_DIR / "generated_results.tex").write_text("\n\n".join(out) + "\n", encoding="utf-8")
print(f"Wrote {REPORT_DIR / 'generated_results.tex'}")
