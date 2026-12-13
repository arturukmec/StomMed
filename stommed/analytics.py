from typing import Any

import numpy as np


DEFAULT_BENCHMARK_CASES = [
    {
        "condition": "Точная формулировка",
        "complaints": "ночная боль от холодного",
        "diagnosis": "острый пульпит 36",
        "expected": "K04.0",
    },
    {
        "condition": "Врачебные сокращения",
        "complaints": "самопроизвольная боль",
        "diagnosis": "остр пульп 36",
        "expected": "K04.0",
    },
    {
        "condition": "Сокращения (периодонтит)",
        "complaints": "боль при накусывании",
        "diagnosis": "хр пер 46",
        "expected": "K04.5",
    },
    {
        "condition": "Кариес с жалобами",
        "complaints": "кратковременная боль от сладкого",
        "diagnosis": "глуб кар 16",
        "expected": "K02.1",
    },
    {
        "condition": "Свободная речь (семантика)",
        "complaints": "сильно реагирует на холодное",
        "diagnosis": "воспаление пульпы зуба 24",
        "expected": "K04.0",
    },
    {
        "condition": "Пустой диагноз (возврат)",
        "complaints": "боль при накусывании",
        "diagnosis": "",
        "expected": "wait_diagnosis",
    },
]


def project_embeddings_2d(
    vectors: list[list[float]],
    query_vector: list[float] | None = None,
) -> tuple[list[tuple[float, float]], tuple[float, float] | None]:
    """Проецирует эмбеддинги (312D -> 2D) методом PCA через SVD для визуализации."""
    if len(vectors) < 2:
        return [(0.0, 0.0) for _ in vectors], (0.0, 0.0) if query_vector else None

    matrix = np.array(vectors, dtype=np.float64)
    mean = matrix.mean(axis=0)
    centered = matrix - mean

    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2].T
    coords = centered @ components

    points_2d = [(round(float(x), 4), round(float(y), 4)) for x, y in coords]

    query_2d: tuple[float, float] | None = None
    if query_vector is not None and len(query_vector) == matrix.shape[1]:
        q_arr = (np.array(query_vector, dtype=np.float64) - mean) @ components
        query_2d = (round(float(q_arr[0]), 4), round(float(q_arr[1]), 4))

    return points_2d, query_2d


def run_benchmark(app: Any, cases: list[dict[str, str]] | None = None) -> list[dict[str, Any]]:
    """Прогоняет серию тестов в разных условиях и возвращает таблицу результатов."""
    test_cases = cases or DEFAULT_BENCHMARK_CASES
    rows: list[dict[str, Any]] = []

    for idx, case in enumerate(test_cases, start=1):
        app.reset_card()
        app.card_fields["complaints"] = case["complaints"]
        app.card_fields["diagnosis"] = case["diagnosis"]

        result = app.process_diagnosis(top_k=5)
        expected = case["expected"]

        if result["status"] == "wait_diagnosis":
            actual = "wait_diagnosis"
            score = 0.0
            tooth = "—"
            mode = "—"
            matched = expected == "wait_diagnosis"
        elif result["status"] == "ok":
            actual = result["icd_code"]
            score = result["score"]
            tooth = result["tooth_fdi"] or "не указан"
            mode = result["search_mode"]
            matched = actual == expected
        else:
            actual = "not_found"
            score = 0.0
            tooth = result.get("tooth_fdi") or "—"
            mode = "—"
            matched = False

        rows.append({
            "№": idx,
            "Условие": case["condition"],
            "Входной диагноз": case["diagnosis"] or "<пусто>",
            "Нормализовано": result.get("normalized_query", "—"),
            "Зуб FDI": tooth,
            "Ожидалось": expected,
            "Получено": actual,
            "Сходство": score,
            "Режим": mode,
            "Время (мс)": result["elapsed_ms"],
            "Статус": "OK" if matched else "FAIL",
        })

    return rows