from pathlib import Path


class SpeechRecognizer:
    """Модуль распознавания речи (GigaAM при load_model=True или эмуляция потока при False)."""

    def __init__(
        self,
        model_name: str = "v3_e2e_rnnt",
        sample_rate: int = 16000,
        stop_token: str = "__STOP__",
        load_model: bool = False,
    ) -> None:
        self.model_name = model_name
        self.sample_rate = sample_rate
        self.stop_token = stop_token
        self.load_model = load_model
        self.model = None
        self.is_listening = False
        self.buffer: list[str] = []

        if self.load_model:
            self.load()

    def load(self) -> None:
        """Загружает предобученную модель GigaAM при включённом флаге load_model."""
        import gigaam

        self.model = gigaam.load_model(self.model_name)

    def start(self) -> None:
        """Переводит модуль в активный режим приёма речи."""
        self.buffer.clear()
        self.is_listening = True

    def stop(self) -> str:
        """Завершает сеанс диктовки и возвращает собранный текст."""
        self.is_listening = False
        return " ".join(self.buffer).strip()

    def process_stream(self, chunks: list[str]) -> str:
        """Принимает фрагменты речи в цикле до сигнала остановки или конца потока."""
        self.start()
        index = 0
        while self.is_listening and index < len(chunks):
            chunk = chunks[index].strip()
            index += 1

            if chunk == self.stop_token:
                break
            if not chunk:
                continue

            self.buffer.append(chunk)

        return self.stop()

    def transcribe_file(self, audio_path: str | Path, fallback_text: str = "") -> str:
        """Распознаёт аудиофайл через GigaAM либо возвращает тестовую строку при load_model=False."""
        if self.model is None:
            return fallback_text.strip()

        result = self.model.transcribe(str(audio_path))
        if isinstance(result, dict):
            segment = result.get("e2e") or result.get("raw")
            return getattr(segment, "text", str(segment)).strip()
        return str(result).strip()