import math
import re
import sqlite3
import struct
import time
from pathlib import Path
from typing import Any


class SemanticDatabase:
    """Класс работы с локальной семантической БД stommed.db (векторный и ключевой поиск)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"Файл базы данных не найден: {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @staticmethod
    def _pack_vector(vector: list[float]) -> bytes:
        return struct.pack(f"{len(vector)}f", *vector)

    @staticmethod
    def _unpack_vector(blob: bytes) -> list[float]:
        count = len(blob) // 4
        return list(struct.unpack(f"{count}f", blob))

    @staticmethod
    def _cosine(vec_a: list[float], vec_b: list[float]) -> float:
        if len(vec_a) != len(vec_b) or not vec_a:
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _word_match_weight(query_word: str, target_word: str) -> float:
        if query_word == target_word:
            return 2.0
        if target_word.startswith(query_word):
            return 1.5
        if (
            len(query_word) >= 5
            and query_word.endswith(("ый", "ая", "ое", "ий", "ой"))
            and target_word.startswith(query_word[:-2])
        ):
            return 1.5
        return 0.0

    def inspect(self) -> dict[str, Any]:
        """Собирает статистику по таблицам, подсказкам, шаблонам и незаполненным векторам."""
        with self._connect() as conn:
            total_codes = conn.execute("SELECT COUNT(*) FROM icd10_codes;").fetchone()[0]
            total_hints = conn.execute(
                "SELECT COUNT(*) FROM icd10_codes WHERE hint IS NOT NULL AND TRIM(hint) != '';"
            ).fetchone()[0]
            total_templates = conn.execute("SELECT COUNT(*) FROM templates;").fetchone()[0]
            codes_without_vec = conn.execute(
                "SELECT COUNT(*) FROM icd10_codes WHERE vector IS NULL;"
            ).fetchone()[0]
            templates_without_vec = conn.execute(
                "SELECT COUNT(*) FROM templates WHERE vector IS NULL;"
            ).fetchone()[0]
            sample_rows = conn.execute(
                "SELECT code, rubric, name FROM icd10_codes ORDER BY code LIMIT 5;"
            ).fetchall()

        return {
            "total_codes": total_codes,
            "total_hints": total_hints,
            "total_templates": total_templates,
            "codes_without_vector": codes_without_vec,
            "templates_without_vector": templates_without_vec,
            "sample": [dict(row) for row in sample_rows],
        }

    def add_record(
        self,
        icd_code: str,
        template_text: str | None = None,
        hint_text: str | None = None,
        code_vector: list[float] | None = None,
        template_vector: list[float] | None = None,
    ) -> bool:
        """Добавляет подсказку или шаблон (и при наличии — вектор) к существующему коду МКБ-10."""
        code = icd_code.strip().upper()
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM icd10_codes WHERE code = ?;", (code,)
            ).fetchone()
            if not exists:
                return False

            if hint_text and hint_text.strip():
                conn.execute(
                    "UPDATE icd10_codes SET hint = ? WHERE code = ?;",
                    (hint_text.strip(), code),
                )

            if code_vector is not None:
                conn.execute(
                    "UPDATE icd10_codes SET vector = ? WHERE code = ?;",
                    (self._pack_vector(code_vector), code),
                )

            if template_text and template_text.strip():
                vec_blob = self._pack_vector(template_vector) if template_vector is not None else None
                conn.execute(
                    "INSERT OR IGNORE INTO templates (icd_code, template_text, vector) VALUES (?, ?, ?);",
                    (code, template_text.strip(), vec_blob),
                )
            conn.commit()
        return True

    def vectorize_missing(
        self,
        vectorizer: Any,
        force: bool = False,
        include_hints: bool = False,
    ) -> dict[str, int]:
        """Заполняет BLOB-векторы в таблицах icd10_codes и templates через переданный векторизатор."""
        t0 = time.perf_counter()
        updated_codes = 0
        updated_templates = 0

        code_sql = (
            "SELECT code, name, hint FROM icd10_codes;"
            if force
            else "SELECT code, name, hint FROM icd10_codes WHERE vector IS NULL;"
        )
        tpl_sql = (
            "SELECT id, template_text FROM templates;"
            if force
            else "SELECT id, template_text FROM templates WHERE vector IS NULL;"
        )

        with self._connect() as conn:
            code_rows = conn.execute(code_sql).fetchall()
            tpl_rows = conn.execute(tpl_sql).fetchall()

            if code_rows or tpl_rows:
                print(
                    f"[SemanticDatabase] Векторизация записей: кодов={len(code_rows)}, шаблонов={len(tpl_rows)}...",
                    flush=True,
                )

            for row in code_rows:
                hint = (row["hint"] or "").strip()
                text = f"{row['name']}. {hint}" if (include_hints and hint) else row["name"]
                vec = vectorizer.encode(text)
                conn.execute(
                    "UPDATE icd10_codes SET vector = ? WHERE code = ?;",
                    (self._pack_vector(vec), row["code"]),
                )
                updated_codes += 1

            for row in tpl_rows:
                vec = vectorizer.encode(row["template_text"])
                conn.execute(
                    "UPDATE templates SET vector = ? WHERE id = ?;",
                    (self._pack_vector(vec), row["id"]),
                )
                updated_templates += 1

            conn.commit()

        if updated_codes or updated_templates:
            print(
                f"[SemanticDatabase] Векторизация завершена за {time.perf_counter() - t0:.2f} с.",
                flush=True,
            )

        return {"codes_vectorized": updated_codes, "templates_vectorized": updated_templates}

    def find_top_diagnoses(
        self,
        normalized_query: str,
        query_vector: list[float] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Запрос № 1 к БД: возвращает топ-K кандидатов МКБ-10 по сходству или ключевым словам."""
        query_words = [w for w in normalized_query.lower().split() if w]
        if not query_words and not query_vector:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT code, rubric, name, hint, vector FROM icd10_codes ORDER BY code;"
            ).fetchall()

        candidates: list[dict[str, Any]] = []

        for row in rows:
            if row["vector"] is not None and query_vector is not None:
                db_vec = self._unpack_vector(row["vector"])
                score = self._cosine(query_vector, db_vec)
                search_mode = "vector"
            else:
                name_words = re.findall(r"\w+", row["name"].lower())
                hint_words = re.findall(r"\w+", (row["hint"] or "").lower())
                if not name_words or not query_words:
                    continue

                name_score = 0.0
                matched_name_words = 0
                hint_hits = 0

                for q_word in query_words:
                    best_w = max(
                        (self._word_match_weight(q_word, n_word) for n_word in name_words),
                        default=0.0,
                    )
                    if best_w > 0.0:
                        name_score += best_w
                        matched_name_words += 1
                    elif any(self._word_match_weight(q_word, h_word) > 0.0 for h_word in hint_words):
                        hint_hits += 1

                if matched_name_words == 0:
                    continue

                score = name_score + (matched_name_words / len(name_words)) + (0.3 * hint_hits)
                search_mode = "keyword"

            candidates.append({
                "code": row["code"],
                "rubric": row["rubric"],
                "name": row["name"],
                "hint": row["hint"] or "Подсказка для кода пока не заполнена.",
                "has_vector": row["vector"] is not None,
                "search_mode": search_mode,
                "score": round(score, 4),
            })

        candidates.sort(key=lambda item: (-item["score"], item["code"]))
        return candidates[:top_k]

    def find_diagnosis(
        self, normalized_query: str, query_vector: list[float] | None = None
    ) -> dict[str, Any] | None:
        """Запрос № 1 к БД: подбор лучшего кода МКБ-10 и подсказки по тексту диагноза."""
        top = self.find_top_diagnoses(normalized_query, query_vector=query_vector, top_k=1)
        return top[0] if top else None

    def find_templates(
        self, icd_code: str, query_vector: list[float] | None = None
    ) -> list[dict[str, Any]]:
        """Запрос № 2 к БД: отбор шаблонов по коду и ранжирование по вектору (если векторы заполнены)."""
        code = icd_code.strip().upper()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, icd_code, template_text, vector FROM templates WHERE icd_code = ? ORDER BY id;",
                (code,),
            ).fetchall()

        templates: list[dict[str, Any]] = []
        for row in rows:
            similarity = None
            if row["vector"] is not None and query_vector is not None:
                similarity = round(self._cosine(query_vector, self._unpack_vector(row["vector"])), 4)

            templates.append({
                "id": row["id"],
                "icd_code": row["icd_code"],
                "text": row["template_text"],
                "has_vector": row["vector"] is not None,
                "score": similarity,
            })

        if any(item["score"] is not None for item in templates):
            templates.sort(key=lambda item: -(item["score"] or 0.0))

        return templates

    def get_all_embeddings(self) -> list[dict[str, Any]]:
        """Выгружает все коды МКБ-10 с заполненными векторами для 2D-визуализации."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT code, rubric, name, hint, vector FROM icd10_codes WHERE vector IS NOT NULL ORDER BY code;"
            ).fetchall()

        return [
            {
                "code": row["code"],
                "rubric": row["rubric"],
                "name": row["name"],
                "hint": row["hint"] or "",
                "vector": self._unpack_vector(row["vector"]),
            }
            for row in rows
        ]