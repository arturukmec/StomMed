import csv
import json
import sqlite3
from pathlib import Path
from typing import Any


class MkbBuilder:
    """Класс подготовки справочника МКБ-10 (K00-K14) и инициализации БД SQLite."""

    STARTER_HINTS = {
        "K02.1": "Поражение эмали и дентина без вскрытия пульпы; кратковременная боль от холодного и сладкого.",
        "K04.0": "Воспаление пульпы: ночные или самопроизвольные боли, длительная реакция на холод.",
        "K04.5": "Хроническое воспаление у верхушки корня; изменения на снимке, дискомфорт при накусывании.",
    }

    STARTER_TEMPLATES = [
        ("K02.1", "Средний кариес: полость в пределах плащевого дентина, зондирование слабо болезненно, перкуссия безболезненна."),
        ("K02.1", "Глубокий кариес: глубокая кариозная полость, зондирование дна болезненно, реакция на холод быстро проходит."),
        ("K04.0", "Острый пульпит: глубокая полость, резкая боль при зондировании рога пульпы, длительная боль от холодного."),
        ("K04.0", "Хронический пульпит: сообщение с полостью зуба, болезненное зондирование, кровоточивость пульпы."),
        ("K04.5", "Хронический периодонтит: зуб изменён в цвете, перкуссия слабо болезненна, на снимке очаг деструкции."),
    ]

    def __init__(self, csv_path: Path, json_path: Path, db_path: Path) -> None:
        self.csv_path = Path(csv_path)
        self.json_path = Path(json_path)
        self.db_path = Path(db_path)

    def parse_csv(self) -> dict[str, list[dict[str, str]]]:
        """Читает CSV Минздрава и разделяет рубрики (15) и конкретные коды K00-K14 (109)."""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Не найден справочник CSV: {self.csv_path}")

        groups: list[dict[str, str]] = []
        codes: list[dict[str, str]] = []

        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, delimiter=";")
            for row in reader:
                code = (row.get("MKB_CODE") or "").strip().replace("К", "K")
                name = (row.get("MKB_NAME") or "").strip()
                actual = (row.get("ACTUAL") or "").strip()

                if actual != "1" or "-" in code:
                    continue

                if code.startswith("K") and len(code) >= 3 and code[1:3].isdigit():
                    num = int(code[1:3])
                    if 0 <= num <= 14:
                        if len(code) == 3:
                            groups.append({"group_code": code, "group_name": name})
                        else:
                            codes.append({"code": code, "group_code": code[:3], "name": name})

        return {"groups": groups, "codes": codes}

    def save_json(self, data: dict[str, list[dict[str, str]]]) -> Path:
        """Сохраняет рубрики и коды МКБ-10 в JSON-файл."""
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        with self.json_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        return self.json_path

    def init_database(
        self, data: dict[str, list[dict[str, str]]] | None = None, force: bool = False
    ) -> dict[str, int]:
        """Создаёт структуру SQLite и наполняет таблицы icd10_codes и templates."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        if data is None:
            if self.json_path.exists():
                with self.json_path.open("r", encoding="utf-8") as file:
                    data = json.load(file)
            else:
                data = self.parse_csv()

        rubrics = {
            g["group_code"]: f"{g['group_code']} — {g['group_name']}"
            for g in data["groups"]
        }
        code_rows = [
            (
                c["code"],
                rubrics.get(c["group_code"], c["group_code"]),
                c["name"],
                self.STARTER_HINTS.get(c["code"], ""),
            )
            for c in data["codes"]
        ]
        available_codes = {row[0] for row in code_rows}
        template_rows = [tpl for tpl in self.STARTER_TEMPLATES if tpl[0] in available_codes]

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            if force:
                conn.execute("DROP TABLE IF EXISTS templates;")
                conn.execute("DROP TABLE IF EXISTS icd10_codes;")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS icd10_codes (
                    code TEXT PRIMARY KEY,
                    rubric TEXT NOT NULL,
                    name TEXT NOT NULL,
                    hint TEXT DEFAULT '',
                    vector BLOB DEFAULT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS templates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    icd_code TEXT NOT NULL,
                    template_text TEXT NOT NULL,
                    vector BLOB DEFAULT NULL,
                    UNIQUE (icd_code, template_text),
                    FOREIGN KEY (icd_code) REFERENCES icd10_codes(code)
                );
                """
            )

            conn.executemany(
                "INSERT OR IGNORE INTO icd10_codes (code, rubric, name, hint) VALUES (?, ?, ?, ?);",
                code_rows,
            )
            conn.executemany(
                "INSERT OR IGNORE INTO templates (icd_code, template_text) VALUES (?, ?);",
                template_rows,
            )
            conn.commit()

            codes_count = conn.execute("SELECT COUNT(*) FROM icd10_codes;").fetchone()[0]
            templates_count = conn.execute("SELECT COUNT(*) FROM templates;").fetchone()[0]

        return {
            "rubrics": len(data["groups"]),
            "codes": codes_count,
            "templates": templates_count,
        }

    def build_all(self, force: bool = False) -> dict[str, int]:
        """Запускает полный цикл: CSV -> JSON -> SQLite."""
        data = self.parse_csv()
        self.save_json(data)
        return self.init_database(data=data, force=force)