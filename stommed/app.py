import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

from .builder import MkbBuilder
from .database import SemanticDatabase
from .speech import SpeechRecognizer
from .vectorizer import TextVectorizer


class App:
    """Главный класс приложения StomMed, реализующий работу по медкарте (пп. 13–30) и блок-схеме."""

    CARD_TEXT_FIELDS = (
        "complaints",
        "anamnesis",
        "comorbidities",
        "objective",
        "diagnostics",
        "diagnosis",
        "clinical_diagnosis",
        "treatment_diary",
        "recommendations",
    )

    UPPER_JAW_FDI = [
        "18", "17", "16", "15", "14", "13", "12", "11",
        "21", "22", "23", "24", "25", "26", "27", "28",
    ]
    LOWER_JAW_FDI = [
        "48", "47", "46", "45", "44", "43", "42", "41",
        "31", "32", "33", "34", "35", "36", "37", "38",
    ]

    def __init__(
        self,
        builder: MkbBuilder,
        speech: SpeechRecognizer,
        vectorizer: TextVectorizer,
        db: SemanticDatabase,
    ) -> None:
        self.builder = builder
        self.speech = speech
        self.vectorizer = vectorizer
        self.db = db
        self.card_fields: dict[str, Any] = {}
        self.reset_card()

    def reset_card(self) -> None:
        """Сбрасывает поля активной карты стоматологического пациента (Приложение 1)."""
        formula = {tooth: "" for tooth in self.UPPER_JAW_FDI + self.LOWER_JAW_FDI}
        self.card_fields = {
            "card_number": "043-2026-001",
            "visit_date": date.today().strftime("%d.%m.%Y"),
            "patient_name": "Иванов Иван Иванович",
            "birth_date": "14.05.1991",
            "gender": "М",
            "allergies": "Аллергоанамнез не отягощён",
            "comorbidities": "Перенесённые и сопутствующие заболевания отрицает",
            "complaints": "",
            "anamnesis": "",
            "objective": "",
            "diagnostics": "",
            "diagnosis": "",
            "clinical_diagnosis": "",
            "treatment_diary": "",
            "recommendations": "",
            "dental_formula": formula,
            "tooth_fdi": None,
            "icd_code": None,
            "icd_name": "",
            "hint": "",
            "templates": [],
        }

    def dictate_field(self, field_name: str, audio_chunks: list[str]) -> str:
        """Имитирует диктовку голосом в выбранное клиническое поле карты."""
        if field_name not in self.CARD_TEXT_FIELDS:
            raise ValueError(f"Неизвестное поле карты: {field_name}")

        recognized_text = self.speech.process_stream(audio_chunks)
        self.card_fields[field_name] = recognized_text
        return recognized_text

    def dictate_audio_bytes(
        self,
        field_name: str,
        audio_bytes: bytes,
        suffix: str = ".wav",
        temp_dir: str | Path | None = None,
        fallback_text: str = "",
    ) -> str:
        """Распознаёт аудио с микрофона/файла через GigaAM и записывает текст в поле карты."""
        if field_name not in self.CARD_TEXT_FIELDS:
            raise ValueError(f"Неизвестное поле карты: {field_name}")

        recognized_text = self.speech.transcribe_bytes(
            audio_bytes=audio_bytes,
            suffix=suffix,
            temp_dir=temp_dir,
            fallback_text=fallback_text,
        )
        self.card_fields[field_name] = recognized_text
        return recognized_text

    @staticmethod
    def _icd_to_formula_mark(icd_code: str) -> str:
        """Преобразует код МКБ-10 в условное обозначение зубной формулы (п. 24)."""
        code = icd_code.upper()
        if code.startswith("K02"):
            return "C"
        if code.startswith(("K04.0", "K04.1", "K04.2")):
            return "P"
        if code.startswith(("K04.4", "K04.5", "K04.6", "K04.7")):
            return "Pt"
        if code.startswith("K05"):
            return "A"
        if code.startswith("K08.1"):
            return "О"
        return "!"

    def update_dental_formula(self, tooth_fdi: str | None, icd_code: str | None) -> None:
        if not tooth_fdi or not icd_code:
            return
        formula = self.card_fields.get("dental_formula", {})
        if tooth_fdi in formula:
            formula[tooth_fdi] = self._icd_to_formula_mark(icd_code)

    def process_diagnosis(self, top_k: int = 5) -> dict[str, Any]:
        """Обрабатывает поле диагноза: при пустом поле возвращает к диктовке, иначе делает 2 запроса в БД."""
        started = time.perf_counter()
        raw_diagnosis = self.card_fields.get("diagnosis", "").strip()
        if not raw_diagnosis:
            return {
                "status": "wait_diagnosis",
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "message": "Поле диагноза (п. 25) пустое — возврат к диктовке (заполните жалобы, анамнез или осмотр).",
            }

        tooth_fdi = self.vectorizer.extract_tooth_fdi(raw_diagnosis)
        normalized_text = self.vectorizer.normalize(raw_diagnosis)
        context_parts = [
            self.card_fields.get("complaints", ""),
            self.card_fields.get("objective", ""),
            raw_diagnosis,
        ]
        query_source = " ".join(part.strip() for part in context_parts if part.strip())
        diagnosis_vector = self.vectorizer.encode(raw_diagnosis)
        ranking_vector = self.vectorizer.encode(query_source)

        # Запрос № 1 в семантическую БД: топ-K кодов МКБ-10 и подсказка
        candidates = self.db.find_top_diagnoses(
            normalized_text, query_vector=diagnosis_vector, top_k=top_k
        )
        if not candidates:
            return {
                "status": "not_found",
                "normalized_query": normalized_text,
                "tooth_fdi": tooth_fdi,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            }

        match = candidates[0]

        # Запрос № 2 в семантическую БД: шаблоны под выбранный код
        templates = self.db.find_templates(match["code"], query_vector=ranking_vector)

        tooth_suffix = f" зуба {tooth_fdi}" if tooth_fdi else ""
        self.card_fields["tooth_fdi"] = tooth_fdi
        self.card_fields["icd_code"] = match["code"]
        self.card_fields["icd_name"] = match["name"]
        self.card_fields["clinical_diagnosis"] = f"{match['code']} — {match['name']}{tooth_suffix}"
        self.card_fields["hint"] = match["hint"]
        self.card_fields["templates"] = templates
        self.update_dental_formula(tooth_fdi, match["code"])

        return {
            "status": "ok",
            "tooth_fdi": tooth_fdi,
            "formula_mark": self._icd_to_formula_mark(match["code"]) if tooth_fdi else None,
            "normalized_query": normalized_text,
            "vector_dim": len(diagnosis_vector),
            "search_mode": match["search_mode"],
            "score": match["score"],
            "icd_code": match["code"],
            "icd_name": match["name"],
            "clinical_diagnosis": self.card_fields["clinical_diagnosis"],
            "rubric": match["rubric"],
            "hint": match["hint"],
            "templates": templates,
            "top_candidates": candidates,
            "query_vector": diagnosis_vector,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    def export_card_text(self) -> str:
        """Формирует текстовый протокол заполненной медицинской карты пациента."""
        formula = self.card_fields.get("dental_formula", {})
        upper_str = " ".join(f"{t}:{formula.get(t) or '-'}" for t in self.UPPER_JAW_FDI)
        lower_str = " ".join(f"{t}:{formula.get(t) or '-'}" for t in self.LOWER_JAW_FDI)

        lines = [
            "МЕДИЦИНСКАЯ КАРТА СТОМАТОЛОГИЧЕСКОГО ПАЦИЕНТА (по форме № 043/у)",
            f"Карта №: {self.card_fields.get('card_number')} | Дата: {self.card_fields.get('visit_date')}",
            f"Пациент: {self.card_fields.get('patient_name')} ({self.card_fields.get('gender')}), д.р.: {self.card_fields.get('birth_date')}",
            f"13. Аллергический анамнез: {self.card_fields.get('allergies')}",
            f"14–15. Перенесённые и сопутствующие заболевания: {self.card_fields.get('comorbidities')}",
            "-" * 70,
            f"17. Жалобы: {self.card_fields.get('complaints') or '—'}",
            f"20. Развитие настоящего заболевания (анамнез): {self.card_fields.get('anamnesis') or '—'}",
            f"21–23. Внешний осмотр и осмотр полости рта: {self.card_fields.get('objective') or '—'}",
            "-" * 70,
            "24. Зубная формула (FDI):",
            f"  Верхняя часть: {upper_str}",
            f"  Нижняя часть:  {lower_str}",
            "-" * 70,
            f"25. Предварительный диагноз: {self.card_fields.get('diagnosis') or '—'}",
            f"27. Данные обследования: {self.card_fields.get('diagnostics') or '—'}",
            f"28. Клинический диагноз: {self.card_fields.get('clinical_diagnosis') or '—'}",
            f"29–30. План и протокол лечения: {self.card_fields.get('treatment_diary') or '—'}",
            f"Рекомендации: {self.card_fields.get('recommendations') or '—'}",
        ]
        return "\n".join(lines)

    def run_self_tests(self) -> bool:
        """Автоматическая проверка всех 5 классов и обоих режимов поиска без загрузки тяжёлых моделей."""
        results: list[tuple[str, bool, str]] = []

        def record(name: str, condition: bool, details: str) -> None:
            results.append((name, condition, details))

        print("=== Запуск модульного тестирования классов StomMed ===")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            tmp_builder = MkbBuilder(
                csv_path=self.builder.csv_path,
                json_path=tmp_path / "mkb_test.json",
                db_path=tmp_path / "test_stommed.db",
            )
            stats = tmp_builder.build_all(force=True)
            record(
                "1. MkbBuilder (CSV -> JSON -> SQLite)",
                stats["rubrics"] > 0 and stats["codes"] > 0 and stats["templates"] > 0,
                f"рубрик={stats['rubrics']}, кодов={stats['codes']}, шаблонов={stats['templates']}",
            )

            tmp_db = SemanticDatabase(tmp_path / "test_stommed.db")
            added_valid = tmp_db.add_record("K02.1", template_text="Тестовый шаблон для проверки.")
            added_invalid = tmp_db.add_record("Z99.9", template_text="Несуществующий код.")
            vec_stats = tmp_db.vectorize_missing(self.vectorizer)
            vec_match = tmp_db.find_diagnosis(
                self.vectorizer.normalize("остр пульп 36"),
                query_vector=self.vectorizer.encode("остр пульп 36"),
            )
            vec_tpls = tmp_db.find_templates(
                "K04.0",
                query_vector=self.vectorizer.encode("ночная боль от холодного острый пульпит"),
            )
            record(
                "2. SemanticDatabase (запись + BLOB-векторы)",
                added_valid is True
                and added_invalid is False
                and vec_stats["codes_vectorized"] == stats["codes"]
                and vec_match is not None
                and vec_match["search_mode"] == "vector"
                and vec_match["code"] == "K04.0"
                and len(vec_tpls) > 0
                and vec_tpls[0]["score"] is not None,
                f"add={added_valid}/{added_invalid}, mode={vec_match['search_mode'] if vec_match else None}, "
                f"код={vec_match['code'] if vec_match else None}, cos_tpl={vec_tpls[0]['score'] if vec_tpls else None}",
            )

        spoken = self.speech.process_stream(["остр", " ", "пульп", "36", "__STOP__", "лишнее"])
        fallback = self.speech.transcribe_file("demo.wav", fallback_text="тестовый поток")
        record(
            "3. SpeechRecognizer (load_model=False, цикл Старт/Стоп)",
            spoken == "остр пульп 36"
            and fallback == "тестовый поток"
            and self.speech.is_listening is False
            and self.speech.model is None,
            f"распознано='{spoken}', model={self.speech.model}",
        )

        norm_text = self.vectorizer.normalize("остр пульп 36")
        tooth = self.vectorizer.extract_tooth_fdi("остр пульп 36")
        vec = self.vectorizer.encode("остр пульп 36")
        unpacked = self.vectorizer.unpack_vector(self.vectorizer.pack_vector(vec))
        sim = self.vectorizer.cosine_similarity(vec, unpacked)
        record(
            "4. TextVectorizer (load_model=False, FDI, BLOB)",
            norm_text == "острый пульпит"
            and tooth == "36"
            and len(vec) == self.vectorizer.vector_dim
            and self.vectorizer.model is None
            and abs(sim - 1.0) < 1e-4,
            f"norm='{norm_text}', зуб={tooth}, dim={len(vec)}, cos={sim}",
        )

        self.reset_card()
        self.dictate_field("complaints", ["Боль при накусывании", "__STOP__"])
        empty_res = self.process_diagnosis()
        record(
            "5. App (пустой диагноз -> возврат в цикл)",
            empty_res["status"] == "wait_diagnosis" and self.card_fields["complaints"] != "",
            f"status={empty_res['status']}, жалобы='{self.card_fields['complaints']}'",
        )

        self.reset_card()
        self.dictate_field("diagnosis", ["остр", "пульп", "36", "__STOP__"])
        res_pulp = self.process_diagnosis()
        record(
            "6. App (диагноз 'остр пульп 36' -> K04.0)",
            res_pulp.get("status") == "ok"
            and res_pulp.get("icd_code") == "K04.0"
            and res_pulp.get("tooth_fdi") == "36"
            and self.card_fields["dental_formula"]["36"] == "P"
            and len(res_pulp.get("templates", [])) > 0,
            f"код={res_pulp.get('icd_code')}, зуб={res_pulp.get('tooth_fdi')}, "
            f"формула[36]={self.card_fields['dental_formula']['36']}, шаблонов={len(res_pulp.get('templates', []))}",
        )

        self.reset_card()
        self.dictate_field("diagnosis", ["хр", "пер", "46", "__STOP__"])
        res_per = self.process_diagnosis()
        record(
            "7. App (диагноз 'хр пер 46' -> K04.5)",
            res_per.get("status") == "ok"
            and res_per.get("icd_code") == "K04.5"
            and res_per.get("tooth_fdi") == "46"
            and self.card_fields["dental_formula"]["46"] == "Pt"
            and len(res_per.get("templates", [])) > 0,
            f"код={res_per.get('icd_code')}, зуб={res_per.get('tooth_fdi')}, "
            f"формула[46]={self.card_fields['dental_formula']['46']}, шаблонов={len(res_per.get('templates', []))}",
        )

        passed = sum(1 for _, ok, _ in results if ok)
        for name, ok, details in results:
            tag = "PASS" if ok else "FAIL"
            print(f"[{tag}] {name} -> {details}")

        print(f"Итог тестирования: {passed}/{len(results)} проверок пройдено.")
        return passed == len(results)