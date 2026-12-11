import tempfile
from pathlib import Path
from typing import Any

from .builder import MkbBuilder
from .database import SemanticDatabase
from .speech import SpeechRecognizer
from .vectorizer import TextVectorizer


class App:
    """Главный класс приложения StomMed, объединяющий все модули по блок-схеме."""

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
        """Сбрасывает поля активной карты пациента в веб-МИС."""
        self.card_fields = {
            "complaints": "",
            "diagnosis": "",
            "tooth_fdi": None,
            "icd_code": None,
            "icd_name": "",
            "hint": "",
            "templates": [],
        }

    def dictate_field(self, field_name: str, audio_chunks: list[str]) -> str:
        """Имитирует диктовку голосом в выбранное поле карты МИС."""
        if field_name not in ("complaints", "diagnosis"):
            raise ValueError(f"Неизвестное поле карты: {field_name}")

        recognized_text = self.speech.process_stream(audio_chunks)
        self.card_fields[field_name] = recognized_text
        return recognized_text

    def process_diagnosis(self) -> dict[str, Any]:
        """Обрабатывает поле диагноза: при пустом поле возвращает в цикл ввода, иначе делает 2 запроса в БД."""
        raw_diagnosis = self.card_fields.get("diagnosis", "").strip()
        if not raw_diagnosis:
            return {
                "status": "wait_diagnosis",
                "message": "Поле диагноза пустое — возврат к диктовке (можно заполнить жалобы или другие поля).",
            }

        tooth_fdi = self.vectorizer.extract_tooth_fdi(raw_diagnosis)
        normalized_text = self.vectorizer.normalize(raw_diagnosis)
        query_source = f"{self.card_fields.get('complaints', '')} {raw_diagnosis}".strip()
        diagnosis_vector = self.vectorizer.encode(raw_diagnosis)
        ranking_vector = self.vectorizer.encode(query_source)

        # Запрос № 1 в семантическую БД: код МКБ-10 и подсказка
        match = self.db.find_diagnosis(normalized_text, query_vector=diagnosis_vector)
        if not match:
            return {
                "status": "not_found",
                "normalized_query": normalized_text,
                "tooth_fdi": tooth_fdi,
            }

        # Запрос № 2 в семантическую БД: шаблоны под выбранный код (с ранжированием при наличии векторов)
        templates = self.db.find_templates(match["code"], query_vector=ranking_vector)

        self.card_fields["tooth_fdi"] = tooth_fdi
        self.card_fields["icd_code"] = match["code"]
        self.card_fields["icd_name"] = match["name"]
        self.card_fields["hint"] = match["hint"]
        self.card_fields["templates"] = templates

        return {
            "status": "ok",
            "tooth_fdi": tooth_fdi,
            "normalized_query": normalized_text,
            "vector_dim": len(diagnosis_vector),
            "search_mode": match["search_mode"],
            "icd_code": match["code"],
            "icd_name": match["name"],
            "hint": match["hint"],
            "templates": templates,
        }

    def run_self_tests(self) -> bool:
        """Автоматическая проверка всех 5 классов и обоих режимов поиска без загрузки тяжёлых моделей."""
        results: list[tuple[str, bool, str]] = []

        def record(name: str, condition: bool, details: str) -> None:
            results.append((name, condition, details))

        print("=== Запуск модульного тестирования классов StomMed ===")

        # 1-2. Тест MkbBuilder + запись и векторный поиск во временной БД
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

        # 3. Тест SpeechRecognizer (флаг load_model=False -> модель не загружена)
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

        # 4. Тест TextVectorizer (флаг load_model=False, сериализация, косинус)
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

        # 5. Тест App — сценарий с пустым диагнозом (возврат по блок-схеме)
        self.reset_card()
        self.dictate_field("complaints", ["Боль при накусывании", "__STOP__"])
        empty_res = self.process_diagnosis()
        record(
            "5. App (пустой диагноз -> возврат в цикл)",
            empty_res["status"] == "wait_diagnosis" and self.card_fields["complaints"] != "",
            f"status={empty_res['status']}, жалобы='{self.card_fields['complaints']}'",
        )

        # 6. Тест App — сквозной сценарий на рабочей БД: острый пульпит 36 -> K04.0
        self.reset_card()
        self.dictate_field("diagnosis", ["остр", "пульп", "36", "__STOP__"])
        res_pulp = self.process_diagnosis()
        record(
            "6. App (диагноз 'остр пульп 36' -> K04.0)",
            res_pulp.get("status") == "ok"
            and res_pulp.get("icd_code") == "K04.0"
            and res_pulp.get("tooth_fdi") == "36"
            and len(res_pulp.get("templates", [])) > 0,
            f"код={res_pulp.get('icd_code')}, зуб={res_pulp.get('tooth_fdi')}, "
            f"режим={res_pulp.get('search_mode')}, шаблонов={len(res_pulp.get('templates', []))}",
        )

        # 7. Тест App — сквозной сценарий на рабочей БД: хронический периодонтит 46 -> K04.5
        self.reset_card()
        self.dictate_field("diagnosis", ["хр", "пер", "46", "__STOP__"])
        res_per = self.process_diagnosis()
        record(
            "7. App (диагноз 'хр пер 46' -> K04.5)",
            res_per.get("status") == "ok"
            and res_per.get("icd_code") == "K04.5"
            and res_per.get("tooth_fdi") == "46"
            and len(res_per.get("templates", [])) > 0,
            f"код={res_per.get('icd_code')}, зуб={res_per.get('tooth_fdi')}, "
            f"режим={res_per.get('search_mode')}, шаблонов={len(res_per.get('templates', []))}",
        )

        passed = sum(1 for _, ok, _ in results if ok)
        for name, ok, details in results:
            tag = "PASS" if ok else "FAIL"
            print(f"[{tag}] {name} -> {details}")

        print(f"Итог тестирования: {passed}/{len(results)} проверок пройдено.")
        return passed == len(results)