from pathlib import Path

from stommed import App, MkbBuilder, SemanticDatabase, SpeechRecognizer, TextVectorizer

LOAD_MODELS = False


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"

    csv_path = data_dir / "1.2.643.5.1.13.13.11.1005_2.27.csv"
    json_path = data_dir / "mkb_k00_k14.json"
    db_path = data_dir / "stommed.db"

    builder = MkbBuilder(csv_path=csv_path, json_path=json_path, db_path=db_path)
    if not db_path.exists():
        builder.build_all()

    speech = SpeechRecognizer(load_model=LOAD_MODELS)
    vectorizer = TextVectorizer(load_model=LOAD_MODELS)
    db = SemanticDatabase(db_path=db_path)
    app = App(builder=builder, speech=speech, vectorizer=vectorizer, db=db)

    info = db.inspect()
    print("=== Состояние рабочей базы stommed.db ===")
    print(
        f"Кодов МКБ-10: {info['total_codes']} | Подсказок: {info['total_hints']} | "
        f"Шаблонов: {info['total_templates']} | Без вектора: {info['codes_without_vector']} кодов, "
        f"{info['templates_without_vector']} шаблонов"
    )
    print(f"Режим моделей (LOAD_MODELS={LOAD_MODELS}): speech={speech.model}, vectorizer={vectorizer.model}\n")

    all_ok = app.run_self_tests()
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()