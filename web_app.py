import os
import sys
import threading
import webbrowser
from datetime import date
from pathlib import Path
from typing import Any

import plotly.offline as py_offline
import sounddevice as sd
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from pydantic import BaseModel

from stommed import App, MkbBuilder, SemanticDatabase, SpeechRecognizer, TextVectorizer
from stommed.analytics import project_embeddings_2d, run_benchmark


def get_work_dir() -> Path:
    env_dir = os.environ.get("STOMMED_WORK_DIR")
    if env_dir:
        return Path(env_dir)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


class AnalyzeRequest(BaseModel):
    complaints: str = ""
    objective: str = ""
    diagnosis: str = ""
    top_k: int = 5


class TemplatesRequest(BaseModel):
    icd_code: str
    complaints: str = ""
    objective: str = ""
    diagnosis: str = ""


class AddRecordRequest(BaseModel):
    icd_code: str
    hint_text: str = ""
    template_text: str = ""


class ExportRequest(BaseModel):
    card_number: str = "043-2026-001"
    visit_date: str = ""
    patient_name: str = ""
    birth_date: str = ""
    gender: str = "М"
    allergies: str = ""
    comorbidities: str = ""
    complaints: str = ""
    anamnesis: str = ""
    objective: str = ""
    diagnostics: str = ""
    diagnosis: str = ""
    clinical_diagnosis: str = ""
    treatment_diary: str = ""
    recommendations: str = ""
    dental_formula: dict[str, str] = {}
    icd_code: str | None = None
    icd_name: str = ""
    tooth_fdi: str | None = None


class WebApp:
    """Веб-приложение StomMed (FastAPI + реальная карта 043/у + потоковая речь по курсору)."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = Path(work_dir)
        self.data_dir = self.work_dir / "data"
        self.models_dir = self.work_dir / "models"
        self.app: App | None = None
        self.server = FastAPI(title="StomMed")
        self._register_routes()

    def prepare_and_verify(self) -> None:
        """Последовательная загрузка моделей, векторизация БД и проверка до открытия сайта."""
        csv_path = self.data_dir / "1.2.643.5.1.13.13.11.1005_2.27.csv"
        json_path = self.data_dir / "mkb_k00_k14.json"
        db_path = self.data_dir / "stommed.db"

        print("=== Подготовка системы StomMed к запуску ===", flush=True)

        print("[1/4] Проверка базы данных stommed.db...", flush=True)
        builder = MkbBuilder(csv_path=csv_path, json_path=json_path, db_path=db_path)
        if not db_path.exists():
            print("      База не найдена — собираю из CSV...", flush=True)
            builder.build_all()
        db = SemanticDatabase(db_path=db_path)
        info = db.inspect()
        print(
            f"      В базе: кодов={info['total_codes']}, подсказок={info['total_hints']}, "
            f"шаблонов={info['total_templates']}, без вектора={info['codes_without_vector']}/{info['templates_without_vector']}",
            flush=True,
        )

        print("[2/4] Загрузка модели векторизации rubert-tiny2...", flush=True)
        vectorizer = TextVectorizer(load_model=True, cache_dir=self.models_dir / "hf")

        print("[3/4] Проверка и векторизация базы данных...", flush=True)
        if info["codes_without_vector"] > 0 or info["templates_without_vector"] > 0:
            vec_res = db.vectorize_missing(vectorizer, force=False, include_hints=True)
            print(
                f"      Векторизовано: кодов={vec_res['codes_vectorized']}, шаблонов={vec_res['templates_vectorized']}",
                flush=True,
            )
        else:
            print("      Все записи в базе уже имеют векторы.", flush=True)

        print("[4/4] Загрузка модели распознавания речи GigaAM и проверка микрофона...", flush=True)
        speech = SpeechRecognizer(load_model=True, download_root=self.models_dir / "gigaam")
        try:
            mic_info = sd.query_devices(kind="input")
            print(f"      Микрофон: {mic_info['name']}", flush=True)
        except Exception as exc:
            print(f"      Предупреждение по микрофону: {exc}", flush=True)

        self.app = App(builder=builder, speech=speech, vectorizer=vectorizer, db=db)
        self.app.card_fields["diagnosis"] = "остр пульп 36"
        check = self.app.process_diagnosis(top_k=1)
        if check.get("status") != "ok":
            raise RuntimeError("Контрольная проверка подбора диагноза не прошла!")
        self.app.reset_card()

        print(
            f"[OK] Проверка пройдена: 'остр пульп 36' -> {check['icd_code']} "
            f"({check['search_mode']}, score={check['score']}, {check['elapsed_ms']} мс)",
            flush=True,
        )
        print("=== Все компоненты готовы. Запускаю веб-приложение... ===", flush=True)

    def _ensure_app(self) -> App:
        if self.app is None:
            self.prepare_and_verify()
        assert self.app is not None
        return self.app

    def _register_routes(self) -> None:
        @self.server.get("/", response_class=HTMLResponse)
        def index() -> HTMLResponse:
            return HTMLResponse(_HTML_PAGE)

        @self.server.get("/plotly.min.js")
        def plotly_js() -> Response:
            return Response(content=py_offline.get_plotlyjs(), media_type="application/javascript")

        @self.server.get("/api/state")
        def api_state() -> dict[str, Any]:
            app = self._ensure_app()
            info = app.db.inspect()
            return {
                "device": f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU",
                "today": date.today().strftime("%d.%m.%Y"),
                "db": info,
                "listening": app.speech.is_listening,
            }

        @self.server.post("/api/speech/start")
        def api_speech_start() -> dict[str, Any]:
            app = self._ensure_app()
            app.speech.start_live("cursor")
            return {"listening": True}

        @self.server.get("/api/speech/poll")
        def api_speech_poll() -> dict[str, Any]:
            app = self._ensure_app()
            return {
                "listening": app.speech.is_listening,
                "chunks": app.speech.pop_live_chunks(),
            }

        @self.server.post("/api/speech/stop")
        def api_speech_stop() -> dict[str, Any]:
            app = self._ensure_app()
            full_text = app.speech.stop_live()
            tail_chunks = app.speech.pop_live_chunks()
            return {
                "listening": False,
                "chunks": tail_chunks,
                "full_text": full_text,
            }

        @self.server.post("/api/analyze")
        def api_analyze(req: AnalyzeRequest) -> dict[str, Any]:
            app = self._ensure_app()
            app.reset_card()
            app.card_fields["complaints"] = req.complaints
            app.card_fields["objective"] = req.objective
            app.card_fields["diagnosis"] = req.diagnosis
            return app.process_diagnosis(top_k=req.top_k)

        @self.server.post("/api/templates")
        def api_templates(req: TemplatesRequest) -> dict[str, Any]:
            app = self._ensure_app()
            ctx = " ".join(p.strip() for p in (req.complaints, req.objective, req.diagnosis) if p.strip())
            vec = app.vectorizer.encode(ctx) if ctx else None
            tpls = app.db.find_templates(req.icd_code, query_vector=vec)
            rows = app.db.find_top_diagnoses(req.icd_code, query_vector=None, top_k=1)
            hint = ""
            with app.db._connect() as conn:
                r = conn.execute("SELECT name, hint, rubric FROM icd10_codes WHERE code = ?;", (req.icd_code,)).fetchone()
                if r:
                    hint = r["hint"] or "Подсказка для кода пока не заполнена."
                    return {
                        "code": req.icd_code,
                        "name": r["name"],
                        "rubric": r["rubric"],
                        "hint": hint,
                        "templates": tpls,
                    }
            return {"code": req.icd_code, "name": "", "rubric": "", "hint": hint, "templates": tpls}

        @self.server.get("/api/map")
        def api_map(query: str = "") -> dict[str, Any]:
            app = self._ensure_app()
            embeddings = app.db.get_all_embeddings()
            q_vec = app.vectorizer.encode(query) if query.strip() else None
            coords, q_2d = project_embeddings_2d([item["vector"] for item in embeddings], query_vector=q_vec)
            points = [
                {
                    "x": coords[i][0],
                    "y": coords[i][1],
                    "code": embeddings[i]["code"],
                    "rubric": embeddings[i]["rubric"],
                    "name": embeddings[i]["name"],
                    "hint": embeddings[i]["hint"] or "—",
                }
                for i in range(len(embeddings))
            ]
            return {"points": points, "query_point": q_2d}

        @self.server.post("/api/db/add")
        def api_db_add(req: AddRecordRequest) -> dict[str, Any]:
            app = self._ensure_app()
            tpl_vec = app.vectorizer.encode(req.template_text) if req.template_text.strip() else None
            ok = app.db.add_record(
                req.icd_code,
                template_text=req.template_text or None,
                hint_text=req.hint_text or None,
                template_vector=tpl_vec,
            )
            return {"ok": ok, "db": app.db.inspect()}

        @self.server.post("/api/db/revectorize")
        def api_db_revectorize() -> dict[str, Any]:
            app = self._ensure_app()
            res = app.db.vectorize_missing(app.vectorizer, force=True, include_hints=True)
            return {"result": res, "db": app.db.inspect()}

        @self.server.post("/api/benchmark")
        def api_benchmark() -> dict[str, Any]:
            app = self._ensure_app()
            rows = run_benchmark(app)
            return {"rows": rows}

        @self.server.post("/api/export", response_class=PlainTextResponse)
        def api_export(req: ExportRequest) -> PlainTextResponse:
            app = self._ensure_app()
            app.reset_card()
            for k, v in req.model_dump().items():
                app.card_fields[k] = v
            return PlainTextResponse(app.export_card_text())

    def run(self, host: str = "127.0.0.1", port: int = 8501, open_browser: bool = True) -> None:
        self.prepare_and_verify()
        url = f"http://{host}:{port}"
        if open_browser:
            threading.Timer(0.9, webbrowser.open, args=(url,)).start()
        print(f"Сервер запущен: {url}", flush=True)
        uvicorn.run(self.server, host=host, port=port, log_level="warning")


_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <title>StomMed — Медкарта стоматологического пациента (043/у)</title>
  <script src="/plotly.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: "Segoe UI", Arial, sans-serif; background: #eef1f5; color: #1f2937; }
    .topbar {
      background: #163a5f; color: #fff; padding: 10px 20px; display: flex;
      justify-content: space-between; align-items: center; position: sticky; top: 0; z-index: 50;
      box-shadow: 0 2px 6px rgba(0,0,0,0.12);
    }
    .topbar .brand { font-weight: 700; font-size: 16px; letter-spacing: 0.3px; }
    .topbar .tabs { display: flex; gap: 8px; }
    .tab-btn {
      background: rgba(255,255,255,0.14); color: #fff; border: none; padding: 7px 14px;
      border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 600;
    }
    .tab-btn.active { background: #fff; color: #163a5f; }
    .sys-badge { font-size: 12px; opacity: 0.9; }

    .container { max-width: 1480px; margin: 16px auto; padding: 0 16px; }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }

    .workspace { display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; align-items: start; }

    /* Реальный бланк карты 043/у */
    .med-card {
      background: #fff; border: 1px solid #cbd5e1; border-radius: 6px;
      padding: 22px 26px; box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .card-doc-header {
      border-bottom: 2px solid #1e293b; padding-bottom: 10px; margin-bottom: 14px;
      display: flex; justify-content: space-between; align-items: flex-end;
    }
    .card-doc-header h1 { margin: 0; font-size: 17px; text-transform: uppercase; letter-spacing: 0.4px; color: #0f172a; }
    .card-doc-header .doc-sub { font-size: 11px; color: #475569; margin-top: 2px; }
    .card-actions-top { display: flex; gap: 8px; align-items: center; }

    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 10px; }
    .grid-5 { display: grid; grid-template-columns: 1fr 1fr 2fr 1fr 0.6fr; gap: 10px; margin-bottom: 10px; }
    .field { display: flex; flex-direction: column; margin-bottom: 10px; }
    .field label { font-size: 12px; font-weight: 600; color: #334155; margin-bottom: 4px; }
    .field input, .field textarea, .field select {
      width: 100%; border: 1px solid #cbd5e1; border-radius: 4px; padding: 7px 9px;
      font-family: inherit; font-size: 13px; background: #fafbfc; transition: border-color .15s, box-shadow .15s;
    }
    .field input:focus, .field textarea:focus, .field select:focus {
      outline: none; border-color: #2563eb; background: #fff;
      box-shadow: 0 0 0 3px rgba(37,99,235,0.14);
    }
    .field.dictation-target input, .field.dictation-target textarea {
      border-color: #ef4444; box-shadow: 0 0 0 2px rgba(239,68,68,0.18);
    }
    textarea { resize: vertical; min-height: 58px; }

    .section-title {
      font-size: 12px; font-weight: 700; text-transform: uppercase; color: #163a5f;
      border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; margin: 14px 0 10px;
    }

    /* Зубная формула 043/у */
    .formula-table { width: 100%; border-collapse: collapse; margin: 6px 0 10px; font-size: 12px; text-align: center; }
    .formula-table th, .formula-table td { border: 1px solid #94a3b8; padding: 4px 2px; min-width: 28px; }
    .formula-table .row-num { background: #f1f5f9; font-weight: 700; color: #1e293b; }
    .formula-table .tooth-cell { cursor: pointer; height: 26px; font-weight: 700; background: #fff; }
    .formula-table .tooth-cell:hover { background: #e0f2fe; }
    .formula-table .tooth-cell.marked { background: #fee2e2; color: #b91c1c; }
    .formula-table .tooth-cell.mark-C { background: #fef3c7; color: #b45309; }
    .formula-table .tooth-cell.mark-P { background: #fee2e2; color: #b91c1c; }
    .formula-table .tooth-cell.mark-Pt { background: #fce7f3; color: #9d174d; }
    .formula-table .tooth-cell.mark-П { background: #dcfce7; color: #166534; }
    .formula-legend { font-size: 11px; color: #64748b; margin-bottom: 10px; }

    /* Боковая панель ассистента */
    .assistant-panel {
      position: sticky; top: 64px; display: flex; flex-direction: column; gap: 12px;
    }
    .panel-box {
      background: #fff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 14px 16px;
      box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .panel-box h3 { margin: 0 0 10px; font-size: 15px; color: #0f172a; }

    .mic-btn {
      width: 100%; padding: 12px; border: none; border-radius: 6px; font-size: 14px;
      font-weight: 700; cursor: pointer; color: #fff; background: #1d4ed8;
      display: flex; align-items: center; justify-content: center; gap: 8px;
    }
    .mic-btn.listening { background: #dc2626; animation: pulse 1.4s infinite; }
    @keyframes pulse {
      0% { box-shadow: 0 0 0 0 rgba(220,38,38,0.45); }
      70% { box-shadow: 0 0 0 10px rgba(220,38,38,0); }
      100% { box-shadow: 0 0 0 0 rgba(220,38,38,0); }
    }
    .mic-status { margin-top: 8px; font-size: 12px; color: #475569; }
    .mic-status strong { color: #0f172a; }

    .btn {
      padding: 7px 12px; border-radius: 5px; border: 1px solid #cbd5e1; background: #f8fafc;
      font-size: 12px; font-weight: 600; cursor: pointer; color: #1e293b;
    }
    .btn:hover { background: #e2e8f0; }
    .btn-primary { background: #163a5f; color: #fff; border-color: #163a5f; }
    .btn-primary:hover { background: #1e4d7b; }

    .status-wait { background: #fef9c3; border: 1px solid #fde047; color: #854d0e; padding: 10px 12px; border-radius: 5px; font-size: 13px; }
    .icd-card { background: #eff6ff; border: 1px solid #93c5fd; border-radius: 5px; padding: 10px 12px; margin-bottom: 10px; }
    .icd-code { font-size: 18px; font-weight: 800; color: #1e3a8a; }
    .icd-meta { font-size: 11px; color: #475569; margin-top: 3px; }
    .hint-box { background: #f0fdf4; border: 1px solid #86efac; border-radius: 5px; padding: 9px 11px; font-size: 12.5px; color: #14532d; margin-bottom: 10px; }

    .cand-list { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    .cand-chip {
      font-size: 11.5px; padding: 4px 8px; border-radius: 4px; border: 1px solid #cbd5e1;
      background: #f8fafc; cursor: pointer;
    }
    .cand-chip.selected { background: #163a5f; color: #fff; border-color: #163a5f; }

    .tpl-card {
      border: 1px solid #e2e8f0; border-radius: 5px; padding: 9px 11px; margin-bottom: 8px;
      background: #fafbfc; font-size: 12.5px;
    }
    .tpl-head { display: flex; justify-content: space-between; font-size: 11px; color: #64748b; margin-bottom: 4px; }

    .charts-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
    .chart-box { background: #fff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px; min-height: 300px; }

    table.bench-table { width: 100%; border-collapse: collapse; font-size: 12.5px; background: #fff; }
    table.bench-table th, table.bench-table td { border: 1px solid #e2e8f0; padding: 7px 9px; text-align: left; }
    table.bench-table th { background: #f1f5f9; }
    .badge-ok { background: #dcfce7; color: #166534; padding: 2px 7px; border-radius: 4px; font-weight: 700; }
    .badge-fail { background: #fee2e2; color: #b91c1c; padding: 2px 7px; border-radius: 4px; font-weight: 700; }
  </style>
</head>
<body>

<div class="topbar">
  <div class="brand">StomMed — Ассистент ведения стоматологической карты</div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('card', this)">Медкарта 043/у</button>
    <button class="tab-btn" onclick="switchTab('map', this)">2D-карта МКБ-10</button>
    <button class="tab-btn" onclick="switchTab('bench', this)">Тесты в разных условиях</button>
  </div>
  <div class="sys-badge" id="sysBadge">Загрузка...</div>
</div>

<div class="container">
  <!-- ВКЛАДКА 1: РЕАЛЬНАЯ КАРТА 043/У + АССИСТЕНТ -->
  <div id="tab-card" class="tab-pane active">
    <div class="workspace">

      <!-- БЛАНК МЕДИЦИНСКОЙ КАРТЫ -->
      <div class="med-card">
        <div class="card-doc-header">
          <div>
            <h1>Медицинская карта стоматологического пациента</h1>
            <div class="doc-sub">Форма № 043/у (Приложение 1, пп. 1–30) — персональные данные не сохраняются в локальной БД знаний</div>
          </div>
          <div class="card-actions-top">
            <select id="demoSelect" class="btn" onchange="loadDemoCase(this.value)">
              <option value="">Загрузить пример...</option>
              <option value="pulp">Кейс: Острый пульпит 36</option>
              <option value="per">Кейс: Хронический периодонтит 46</option>
              <option value="car">Кейс: Кариес дентина 16</option>
            </select>
            <button class="btn" onclick="clearCard()">Очистить карту</button>
            <button class="btn btn-primary" onclick="exportCard()">Скачать (.txt)</button>
          </div>
        </div>

        <div class="grid-5">
          <div class="field"><label>Карта №</label><input id="card_number" value="043-2026-001" /></div>
          <div class="field"><label>Дата заполнения</label><input id="visit_date" /></div>
          <div class="field"><label>Фамилия, имя, отчество</label><input id="patient_name" value="Иванов Иван Иванович" /></div>
          <div class="field"><label>Дата рождения</label><input id="birth_date" value="14.05.1991" /></div>
          <div class="field"><label>Пол</label><select id="gender"><option>М</option><option>Ж</option></select></div>
        </div>

        <div class="grid-2">
          <div class="field"><label>13. Аллергический анамнез</label><input id="allergies" class="dictatable" data-label="13. Аллергический анамнез" placeholder="Например: не отягощён" /></div>
          <div class="field"><label>14–15. Перенесённые и сопутствующие заболевания</label><input id="comorbidities" class="dictatable" data-label="14–15. Сопутствующие заболевания" placeholder="Со слов пациента..." /></div>
        </div>

        <div class="section-title">Расспрос и объективное обследование</div>
        <div class="grid-2">
          <div class="field"><label>17. Жалобы</label><textarea id="complaints" class="dictatable" data-label="17. Жалобы" placeholder="Поставьте курсор и продиктуйте или введите жалобы..."></textarea></div>
          <div class="field"><label>20. Развитие настоящего заболевания (анамнез)</label><textarea id="anamnesis" class="dictatable" data-label="20. Анамнез заболевания" placeholder="Длительность, проводилось ли лечение..."></textarea></div>
        </div>
        <div class="grid-2">
          <div class="field"><label>21–23. Внешний осмотр, преддверие и полость рта</label><textarea id="objective" class="dictatable" data-label="21–23. Объективный осмотр" placeholder="Состояние зуба, зондирование, перкуссия, слизистая..."></textarea></div>
          <div class="field"><label>27. Данные обследования (рентген, ЭОД)</label><textarea id="diagnostics" class="dictatable" data-label="27. Данные обследования" placeholder="Рентгенограмма, ЭОД..."></textarea></div>
        </div>

        <div class="section-title">24. Зубная формула (FDI)</div>
        <table class="formula-table" id="formulaTable"></table>
        <div class="formula-legend">Клик по ячейке меняет отметку вручную: <b>C</b> — кариес, <b>P</b> — пульпит, <b>Pt</b> — периодонтит, <b>A</b> — пародонтит, <b>П</b> — пломба, <b>К</b> — коронка, <b>О</b> — отсутствует</div>

        <div class="section-title">Диагностика и протокол лечения</div>
        <div class="grid-2">
          <div class="field"><label>25. Предварительный диагноз (ключевое поле для МКБ-10)</label><input id="diagnosis" class="dictatable" data-label="25. Предварительный диагноз" placeholder="Напр.: остр пульп 36" /></div>
          <div class="field"><label>28. Клинический диагноз</label><input id="clinical_diagnosis" class="dictatable" data-label="28. Клинический диагноз" placeholder="Подставляется автоматически после подбора" /></div>
        </div>
        <div class="grid-2">
          <div class="field"><label>29–30. План и протокол лечения</label><textarea id="treatment_diary" class="dictatable" data-label="29–30. Протокол лечения" style="min-height:86px" placeholder="Сюда вставляются шаблоны из панели справа или диктуется лечение..."></textarea></div>
          <div class="field"><label>Рекомендации пациенту</label><textarea id="recommendations" class="dictatable" data-label="Рекомендации" style="min-height:86px" placeholder="Рекомендации, повторная явка..."></textarea></div>
        </div>
      </div>

      <!-- ПРАВАЯ ПАНЕЛЬ АССИСТЕНТА -->
      <div class="assistant-panel">
        <div class="panel-box">
          <h3>Голосовой ввод (по положению курсора)</h3>
          <button id="micBtn" class="mic-btn" onclick="toggleMic()">🎤 Старт диктовки</button>
          <div class="mic-status">
            Активное поле для вставки: <strong id="activeFieldLabel">17. Жалобы</strong><br />
            <span id="micStateHint">Нажмите «Старт» и кликните в любое поле карты — речь сразу пойдёт туда.</span>
          </div>
        </div>

        <div class="panel-box">
          <h3>Ассистент StomMed (МКБ-10 и протоколы)</h3>
          <div id="assistantContent">
            <div class="status-wait">Поле <b>25. Предварительный диагноз</b> пустое — заполняйте жалобы/осмотр или продиктуйте диагноз для подбора кода.</div>
          </div>
        </div>
      </div>

    </div>

    <!-- ГРАФИКИ 1 и 2 -->
    <div id="cardChartsRow" class="charts-row" style="display:none;">
      <div class="chart-box"><div id="chartCandidates"></div></div>
      <div class="chart-box"><div id="chartTemplates"></div></div>
    </div>
  </div>

  <!-- ВКЛАДКА 2: 2D КАРТА МКБ-10 -->
  <div id="tab-map" class="tab-pane">
    <div class="panel-box" style="margin-bottom:14px;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <div>
          <h3 style="margin:0;">Семантическая карта 109 кодов МКБ-10 (PCA 2D по векторам rubert-tiny2)</h3>
          <div style="font-size:12px; color:#64748b;" id="dbStatsLine"></div>
        </div>
        <button class="btn btn-primary" onclick="revectorizeDb()">Пересчитать векторы БД</button>
      </div>
      <div id="chartMap" style="height:540px; margin-top:10px;"></div>
    </div>

    <div class="panel-box">
      <h3>Добавить шаблон или подсказку в stommed.db</h3>
      <div class="grid-2">
        <div class="field"><label>Код МКБ-10</label><select id="addCode"></select></div>
        <div class="field"><label>Обновить подсказку (опционально)</label><input id="addHint" /></div>
      </div>
      <div class="field"><label>Новый шаблон протокола</label><textarea id="addTpl"></textarea></div>
      <button class="btn btn-primary" onclick="addRecordToDb()">Сохранить и векторизовать</button>
      <span id="addStatus" style="margin-left:10px; font-size:12px;"></span>
    </div>
  </div>

  <!-- ВКЛАДКА 3: ТЕСТИРОВАНИЕ В РАЗНЫХ УСЛОВИЯХ -->
  <div id="tab-bench" class="tab-pane">
    <div class="panel-box" style="margin-bottom:14px;">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <h3 style="margin:0;">Автоматическое тестирование в различных условиях</h3>
        <button class="btn btn-primary" onclick="runBenchmark()">Запустить пакет тестов</button>
      </div>
      <div id="benchSummary" style="margin:10px 0; font-size:13px;"></div>
      <div id="benchTableWrap"></div>
    </div>
    <div class="chart-box"><div id="chartBench"></div></div>
  </div>
</div>

<script>
  const UPPER = ["18","17","16","15","14","13","12","11","21","22","23","24","25","26","27","28"];
  const LOWER = ["48","47","46","45","44","43","42","41","31","32","33","34","35","36","37","38"];
  const MARKS = ["", "C", "P", "Pt", "A", "П", "К", "О", "R"];

  const formulaState = {};
  [...UPPER, ...LOWER].forEach(t => formulaState[t] = "");

  let activeInputEl = document.getElementById("complaints");
  let isListening = false;
  let pollTimer = null;
  let analyzeTimer = null;
  let lastAnalyzedResult = null;

  function renderFormula() {
    const tbl = document.getElementById("formulaTable");
    const makeRow = (teeth, isStatus) => {
      const cells = teeth.map(t => {
        if (!isStatus) return `<td class="row-num">${t}</td>`;
        const val = formulaState[t] || "";
        const cls = val ? `tooth-cell marked mark-${val}` : "tooth-cell";
        return `<td class="${cls}" onclick="cycleTooth('${t}')">${val || "—"}</td>`;
      }).join("");
      return `<tr>${cells}</tr>`;
    };
    tbl.innerHTML = makeRow(UPPER, true) + makeRow(UPPER, false) + makeRow(LOWER, false) + makeRow(LOWER, true);
  }

  function cycleTooth(t) {
    const idx = MARKS.indexOf(formulaState[t] || "");
    formulaState[t] = MARKS[(idx + 1) % MARKS.length];
    renderFormula();
  }

  // Отслеживаем, в какое поле пользователь поставил курсор
  document.querySelectorAll(".dictatable").forEach(el => {
    el.addEventListener("focus", () => {
      document.querySelectorAll(".field").forEach(f => f.classList.remove("dictation-target"));
      activeInputEl = el;
      if (isListening) el.closest(".field").classList.add("dictation-target");
      document.getElementById("activeFieldLabel").textContent = el.dataset.label || el.id;
    });
  });

  // Автоматический динамический анализ при заполнении поля 25. Предварительный диагноз
  document.getElementById("diagnosis").addEventListener("input", () => {
    clearTimeout(analyzeTimer);
    analyzeTimer = setTimeout(runAnalyze, 450);
  });

  function insertTextAtCursor(el, text) {
    if (!el || !text) return;
    const start = typeof el.selectionStart === "number" ? el.selectionStart : el.value.length;
    const end = typeof el.selectionEnd === "number" ? el.selectionEnd : el.value.length;
    const before = el.value.slice(0, start);
    const after = el.value.slice(end);
    const prefix = before && !/\s$/.test(before) ? " " : "";
    const suffix = after && !/^\s/.test(after) ? " " : "";
    const inserted = prefix + text + suffix;
    el.value = before + inserted + after;
    const newPos = before.length + inserted.length;
    if (typeof el.setSelectionRange === "function") el.setSelectionRange(newPos, newPos);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }

  async function toggleMic() {
    const btn = document.getElementById("micBtn");
    if (!isListening) {
      await fetch("/api/speech/start", { method: "POST" });
      isListening = true;
      btn.classList.add("listening");
      btn.textContent = "⏹ Стоп диктовки";
      document.getElementById("micStateHint").textContent = "Идёт запись — ставьте курсор в нужное поле и говорите.";
      if (activeInputEl) {
        activeInputEl.focus();
        activeInputEl.closest(".field").classList.add("dictation-target");
      }
      pollTimer = setInterval(pollSpeech, 450);
    } else {
      clearInterval(pollTimer);
      const resp = await fetch("/api/speech/stop", { method: "POST" });
      const data = await resp.json();
      if (data.chunks && data.chunks.length) {
        data.chunks.forEach(c => insertTextAtCursor(activeInputEl, c));
      }
      isListening = false;
      btn.classList.remove("listening");
      btn.textContent = "🎤 Старт диктовки";
      document.getElementById("micStateHint").textContent = "Нажмите «Старт» и кликните в любое поле карты — речь сразу пойдёт туда.";
      document.querySelectorAll(".field").forEach(f => f.classList.remove("dictation-target"));
      await runAnalyze();
    }
  }

  async function pollSpeech() {
    if (!isListening) return;
    const resp = await fetch("/api/speech/poll");
    const data = await resp.json();
    if (data.chunks && data.chunks.length) {
      data.chunks.forEach(c => insertTextAtCursor(activeInputEl, c));
    }
  }

  async function runAnalyze() {
    const complaints = document.getElementById("complaints").value;
    const objective = document.getElementById("objective").value;
    const diagnosis = document.getElementById("diagnosis").value;

    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ complaints, objective, diagnosis, top_k: 5 }),
    });
    const res = await resp.json();
    lastAnalyzedResult = res;

    const box = document.getElementById("assistantContent");
    const chartsRow = document.getElementById("cardChartsRow");

    if (res.status === "wait_diagnosis") {
      box.innerHTML = `<div class="status-wait">${res.message}</div>`;
      chartsRow.style.display = "none";
      return;
    }
    if (res.status === "not_found") {
      box.innerHTML = `<div class="status-wait">Совпадений в базе не найдено. Уточните формулировку диагноза.</div>`;
      chartsRow.style.display = "none";
      return;
    }

    document.getElementById("clinical_diagnosis").value = res.clinical_diagnosis || "";
    if (res.tooth_fdi && formulaState.hasOwnProperty(res.tooth_fdi)) {
      formulaState[res.tooth_fdi] = res.formula_mark || "!";
      renderFormula();
    }

    renderAssistantResult(res);
    chartsRow.style.display = "grid";
    drawCandidateCharts(res);
  }

  function renderAssistantResult(res) {
    const box = document.getElementById("assistantContent");
    const candsHtml = (res.top_candidates || []).map((c, idx) =>
      `<button class="cand-chip ${c.code === res.icd_code ? 'selected' : ''}" onclick="selectCandidate('${c.code}')">${c.code} (${c.score})</button>`
    ).join("");

    const tplsHtml = (res.templates && res.templates.length)
      ? res.templates.map((t, i) => `
          <div class="tpl-card">
            <div class="tpl-head"><span>Шаблон № ${i+1}</span><span>${t.score !== null ? 'cos=' + t.score : ''}</span></div>
            <div style="margin-bottom:6px;">${t.text}</div>
            <button class="btn" onclick='insertTemplate(${JSON.stringify(t.text)})'>+ Вставить в протокол</button>
          </div>
        `).join("")
      : `<div style="font-size:12px; color:#64748b;">Для выбранного кода шаблонов пока нет.</div>`;

    box.innerHTML = `
      <div class="icd-card">
        <div class="icd-code">${res.icd_code} — ${res.icd_name}</div>
        <div class="icd-meta">${res.rubric} | Зуб FDI: <b>${res.tooth_fdi || "—"}</b> | Поиск: <b>${res.search_mode}</b> (${res.elapsed_ms} мс)</div>
      </div>
      <div class="hint-box"><b>Клиническая подсказка:</b> ${res.hint}</div>
      <div style="font-size:11.5px; font-weight:700; color:#475569; margin-bottom:5px;">Варианты кодов (можно переключить):</div>
      <div class="cand-list">${candsHtml}</div>
      <div style="font-size:11.5px; font-weight:700; color:#475569; margin-bottom:6px;">Шаблоны для протокола (п. 30):</div>
      ${tplsHtml}
    `;
  }

  async function selectCandidate(code) {
    const resp = await fetch("/api/templates", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        icd_code: code,
        complaints: document.getElementById("complaints").value,
        objective: document.getElementById("objective").value,
        diagnosis: document.getElementById("diagnosis").value,
      }),
    });
    const data = await resp.json();
    if (!lastAnalyzedResult) return;
    lastAnalyzedResult.icd_code = data.code;
    lastAnalyzedResult.icd_name = data.name;
    lastAnalyzedResult.rubric = data.rubric;
    lastAnalyzedResult.hint = data.hint;
    lastAnalyzedResult.templates = data.templates;
    const toothSuffix = lastAnalyzedResult.tooth_fdi ? ` зуба ${lastAnalyzedResult.tooth_fdi}` : "";
    document.getElementById("clinical_diagnosis").value = `${data.code} — ${data.name}${toothSuffix}`;
    renderAssistantResult(lastAnalyzedResult);
    drawCandidateCharts(lastAnalyzedResult);
  }

  function insertTemplate(text) {
    const diary = document.getElementById("treatment_diary");
    diary.value = diary.value.trim() ? `${diary.value.trim()}\n${text}` : text;
  }

  function drawCandidateCharts(res) {
    const cands = [...(res.top_candidates || [])].reverse();
    Plotly.newPlot("chartCandidates", [{
      type: "bar",
      orientation: "h",
      x: cands.map(c => c.score),
      y: cands.map(c => `${c.code} — ${c.name.slice(0, 28)}`),
      text: cands.map(c => c.score),
      marker: { color: "#1d4ed8" },
      hovertext: cands.map(c => `${c.code}: ${c.name}`),
    }], {
      title: { text: "График 1. Топ-5 кандидатов МКБ-10 по сходству", font: { size: 13 } },
      margin: { l: 190, r: 20, t: 40, b: 35 }, height: 290,
    }, { responsive: true });

    const tpls = res.templates || [];
    if (tpls.length) {
      Plotly.newPlot("chartTemplates", [{
        type: "bar",
        x: tpls.map((_, i) => `Шаблон №${i+1}`),
        y: tpls.map(t => t.score !== null ? t.score : 1),
        marker: { color: "#0d9488" },
        hovertext: tpls.map(t => t.text.slice(0, 90) + "..."),
      }], {
        title: { text: "График 2. Ранжирование шаблонов под жалобы и осмотр", font: { size: 13 } },
        margin: { l: 45, r: 20, t: 40, b: 35 }, height: 290,
      }, { responsive: true });
    } else {
      document.getElementById("chartTemplates").innerHTML = "<div style='padding:20px;color:#64748b;font-size:13px;'>Для выбранного кода нет шаблонов.</div>";
    }
  }

  async function loadMapTab() {
    const diag = document.getElementById("diagnosis").value;
    const resp = await fetch(`/api/map?query=${encodeURIComponent(diag)}`);
    const data = await resp.json();

    const byRubric = {};
    const codeSelect = document.getElementById("addCode");
    codeSelect.innerHTML = "";
    data.points.forEach(p => {
      if (!byRubric[p.rubric]) byRubric[p.rubric] = [];
      byRubric[p.rubric].push(p);
      const opt = document.createElement("option");
      opt.value = p.code; opt.textContent = `${p.code} — ${p.name}`;
      codeSelect.appendChild(opt);
    });

    const traces = Object.keys(byRubric).sort().map(rub => ({
      type: "scatter", mode: "markers", name: rub.slice(0, 36),
      x: byRubric[rub].map(p => p.x), y: byRubric[rub].map(p => p.y),
      text: byRubric[rub].map(p => `${p.code}: ${p.name}`),
      marker: { size: 9 },
    }));
    if (data.query_point) {
      traces.push({
        type: "scatter", mode: "markers+text", name: "Текущий запрос",
        x: [data.query_point[0]], y: [data.query_point[1]],
        text: ["Запрос"], textposition: "top center",
        marker: { size: 16, color: "red", symbol: "star" },
      });
    }
    Plotly.newPlot("chartMap", traces, {
      title: { text: "График 3. Семантическая карта 109 кодов МКБ-10 (PCA 2D)", font: { size: 14 } },
      margin: { l: 40, r: 20, t: 45, b: 40 },
    }, { responsive: true });
  }

  async function revectorizeDb() {
    const resp = await fetch("/api/db/revectorize", { method: "POST" });
    const data = await resp.json();
    updateSysBadge(data.db);
    await loadMapTab();
  }

  async function addRecordToDb() {
    const resp = await fetch("/api/db/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        icd_code: document.getElementById("addCode").value,
        hint_text: document.getElementById("addHint").value,
        template_text: document.getElementById("addTpl").value,
      }),
    });
    const data = await resp.json();
    document.getElementById("addStatus").textContent = data.ok ? "Сохранено и векторизовано." : "Ошибка добавления.";
    updateSysBadge(data.db);
  }

  async function runBenchmark() {
    const resp = await fetch("/api/benchmark", { method: "POST" });
    const data = await resp.json();
    const rows = data.rows;
    const passed = rows.filter(r => r.Статус === "OK").length;
    document.getElementById("benchSummary").innerHTML = `Пройдено сценариев: <b>${passed} из ${rows.length}</b>`;

    const cols = ["№", "Условие", "Входной диагноз", "Нормализовано", "Зуб FDI", "Ожидалось", "Получено", "Сходство", "Режим", "Время (мс)", "Статус"];
    const head = `<tr>${cols.map(c => `<th>${c}</th>`).join("")}</tr>`;
    const body = rows.map(r => `<tr>${cols.map(c => {
      if (c === "Статус") return `<td><span class="${r[c] === 'OK' ? 'badge-ok' : 'badge-fail'}">${r[c]}</span></td>`;
      return `<td>${r[c]}</td>`;
    }).join("")}</tr>`).join("");
    document.getElementById("benchTableWrap").innerHTML = `<table class="bench-table">${head}${body}</table>`;

    Plotly.newPlot("chartBench", [{
      type: "bar",
      x: rows.map(r => r["Условие"]),
      y: rows.map(r => r["Время (мс)"]),
      text: rows.map(r => r["Получено"]),
      marker: { color: rows.map(r => r["Статус"] === "OK" ? "#16a34a" : "#dc2626") },
    }], {
      title: { text: "График 4. Время обработки (мс) по разным условиям ввода", font: { size: 14 } },
      margin: { l: 50, r: 20, t: 45, b: 60 }, height: 340,
    }, { responsive: true });
  }

  function clearCard() {
    ["allergies","comorbidities","complaints","anamnesis","objective","diagnostics","diagnosis","clinical_diagnosis","treatment_diary","recommendations"].forEach(id => {
      document.getElementById(id).value = "";
    });
    Object.keys(formulaState).forEach(k => formulaState[k] = "");
    renderFormula();
    runAnalyze();
  }

  function loadDemoCase(key) {
    if (!key) return;
    const cases = {
      pulp: {
        complaints: "Острая приступообразная боль в зубе 36, усиливается ночью и от холодного.",
        anamnesis: "Боль появилась 2 дня назад, ранее зуб 36 не лечен.",
        objective: "Глубокая кариозная полость в зубе 36, зондирование болезненно в одной точке.",
        diagnostics: "Рентгенограмма 36: изменений у верхушек корней нет.",
        diagnosis: "остр пульп 36",
      },
      per: {
        complaints: "Ноющая боль при накусывании на зуб 46.",
        anamnesis: "Зуб лечен более 5 лет назад, пломба сколота.",
        objective: "Коронка зуба 46 изменена в цвете, перкуссия слабо болезненна.",
        diagnostics: "Рентгенограмма 46: очаг деструкции у дистального корня.",
        diagnosis: "хр пер 46",
      },
      car: {
        complaints: "Кратковременная боль от сладкого и холодного в зубе 16.",
        anamnesis: "Полость появилась 3 месяца назад.",
        objective: "Кариозная полость в пределах дентина, зондирование по эмалево-дентинной границе.",
        diagnostics: "ЭОД 6 мкА.",
        diagnosis: "глуб кар 16",
      },
    };
    clearCard();
    Object.entries(cases[key]).forEach(([id, val]) => document.getElementById(id).value = val);
    runAnalyze();
    document.getElementById("demoSelect").value = "";
  }

  async function exportCard() {
    const payload = {
      card_number: document.getElementById("card_number").value,
      visit_date: document.getElementById("visit_date").value,
      patient_name: document.getElementById("patient_name").value,
      birth_date: document.getElementById("birth_date").value,
      gender: document.getElementById("gender").value,
      allergies: document.getElementById("allergies").value,
      comorbidities: document.getElementById("comorbidities").value,
      complaints: document.getElementById("complaints").value,
      anamnesis: document.getElementById("anamnesis").value,
      objective: document.getElementById("objective").value,
      diagnostics: document.getElementById("diagnostics").value,
      diagnosis: document.getElementById("diagnosis").value,
      clinical_diagnosis: document.getElementById("clinical_diagnosis").value,
      treatment_diary: document.getElementById("treatment_diary").value,
      recommendations: document.getElementById("recommendations").value,
      dental_formula: formulaState,
      icd_code: lastAnalyzedResult ? lastAnalyzedResult.icd_code : null,
      icd_name: lastAnalyzedResult ? lastAnalyzedResult.icd_name : "",
      tooth_fdi: lastAnalyzedResult ? lastAnalyzedResult.tooth_fdi : null,
    };
    const resp = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const text = await resp.text();
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `card_${payload.card_number}.txt`;
    a.click();
  }

  function switchTab(name, btn) {
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.getElementById("tab-" + name).classList.add("active");
    btn.classList.add("active");
    if (name === "map") loadMapTab();
  }

  function updateSysBadge(db) {
    document.getElementById("dbStatsLine").textContent =
      `Кодов: ${db.total_codes} | Подсказок: ${db.total_hints} | Шаблонов: ${db.total_templates} | Без вектора: ${db.codes_without_vector}`;
  }

  async function init() {
    renderFormula();
    const resp = await fetch("/api/state");
    const stData = await resp.json();
    document.getElementById("visit_date").value = stData.today;
    document.getElementById("sysBadge").textContent =
      `${stData.device} | Кодов МКБ-10: ${stData.db.total_codes} | Шаблонов: ${stData.db.total_templates}`;
    updateSysBadge(stData.db);
  }
  init();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    WebApp(get_work_dir()).run()