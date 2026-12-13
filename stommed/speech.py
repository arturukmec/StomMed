import queue
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


class SpeechRecognizer:
    """Модуль потокового распознавания речи с микрофона (GigaAM при load_model=True)."""

    def __init__(
        self,
        model_name: str = "v3_e2e_rnnt",
        sample_rate: int = 16000,
        stop_token: str = "__STOP__",
        load_model: bool = False,
        download_root: str | Path | None = None,
        fp16_encoder: bool = False,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.sample_rate = sample_rate
        self.stop_token = stop_token
        self.load_model = load_model
        self.download_root = Path(download_root) if download_root else None
        self.fp16_encoder = fp16_encoder
        self.device = device
        self.model = None
        self.is_listening = False
        self.buffer: list[str] = []

        self._lock = threading.Lock()
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stop_event = threading.Event()
        self._stream = None
        self._worker_thread: threading.Thread | None = None
        self._live_segments: list[str] = []
        self._pending_chunks: list[str] = []

        if self.load_model:
            self.load()

    @staticmethod
    def _extract_text(decoded: Any) -> str:
        """Достаёт чистую строку из ответа GigaAM (убирает списки и кортежи с токенами)."""
        while isinstance(decoded, (list, tuple)) and len(decoded) > 0:
            decoded = decoded[0]
        if isinstance(decoded, dict):
            seg = decoded.get("e2e") or decoded.get("raw") or ""
            return getattr(seg, "text", str(seg)).strip()
        return getattr(decoded, "text", str(decoded)).strip()

    @staticmethod
    def _patch_gigaam_audio_without_ffmpeg() -> None:
        if shutil.which("ffmpeg") is not None:
            return

        import gigaam.model as g_model
        import gigaam.preprocess as g_prep
        import soundfile as sf
        import torchaudio

        def load_audio_no_ffmpeg(audio_path: str, sample_rate: int = 16000) -> torch.Tensor:
            data, sr = sf.read(str(audio_path), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            tensor = torch.from_numpy(data)
            if sr != sample_rate:
                tensor = torchaudio.functional.resample(tensor.unsqueeze(0), sr, sample_rate).squeeze(0)
            return tensor

        g_prep.load_audio = load_audio_no_ffmpeg
        g_model.load_audio = load_audio_no_ffmpeg

    def load(self) -> None:
        import gigaam

        t0 = time.perf_counter()
        target = self.download_root if self.download_root else "стандартный кэш"
        print(f"[SpeechRecognizer] Загружаю модель GigaAM ({self.model_name}) в {target}...", flush=True)

        self._patch_gigaam_audio_without_ffmpeg()
        if shutil.which("ffmpeg") is None:
            print("[SpeechRecognizer] Системный ffmpeg не найден — включён движок soundfile/torchaudio.", flush=True)

        kwargs: dict = {"fp16_encoder": self.fp16_encoder}
        if self.download_root is not None:
            self.download_root.mkdir(parents=True, exist_ok=True)
            kwargs["download_root"] = str(self.download_root)
        if self.device is not None:
            kwargs["device"] = self.device

        self.model = gigaam.load_model(self.model_name, **kwargs)
        print(f"[SpeechRecognizer] GigaAM загружена за {time.perf_counter() - t0:.2f} с.", flush=True)

    def start(self) -> None:
        self.buffer.clear()
        self.is_listening = True

    def stop(self) -> str:
        self.is_listening = False
        return " ".join(self.buffer).strip()

    def process_stream(self, chunks: list[str]) -> str:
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

    def transcribe_array(self, audio_f32: np.ndarray) -> str:
        if self.model is None or audio_f32.size < int(0.25 * self.sample_rate):
            return ""

        try:
            device = next(self.model.parameters()).device
            wav = torch.from_numpy(audio_f32).float().to(device).unsqueeze(0)
            length = torch.tensor([wav.shape[1]], dtype=torch.long, device=device)
            with torch.inference_mode():
                encoded, encoded_len = self.model.forward(wav, length)
                decoded = self.model.decoding.decode(self.model.head, encoded, encoded_len)
            return self._extract_text(decoded)
        except Exception:
            import soundfile as sf

            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                sf.write(str(tmp_path), audio_f32, self.sample_rate)
                return self.transcribe_file(tmp_path)
            finally:
                if tmp_path and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

    def start_live(self, field_name: str = "cursor") -> None:
        if self.is_listening:
            self.stop_live()

        import sounddevice as sd

        with self._lock:
            self._live_segments.clear()
            self._pending_chunks.clear()

        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

        self._stop_event.clear()
        block_size = int(0.1 * self.sample_rate)

        def audio_callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            if not self._stop_event.is_set():
                self._audio_queue.put(indata[:, 0].copy())

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            callback=audio_callback,
        )
        self._stream.start()
        self.is_listening = True

        self._worker_thread = threading.Thread(target=self._live_worker, daemon=True)
        self._worker_thread.start()
        print("[SpeechRecognizer] Старт потокового распознавания речи...", flush=True)

    def _live_worker(self) -> None:
        pre_roll: list[np.ndarray] = []
        speech_blocks: list[np.ndarray] = []
        speaking = False
        silence_count = 0
        threshold = 0.012

        def flush_utterance() -> None:
            nonlocal speech_blocks, speaking, silence_count
            if len(speech_blocks) >= 3:
                chunk = np.concatenate(speech_blocks)
                text = self.transcribe_array(chunk)
                if text:
                    with self._lock:
                        self._live_segments.append(text)
                        self._pending_chunks.append(text)
                    print(f"[SpeechRecognizer] + '{text}'", flush=True)
            speech_blocks = []
            speaking = False
            silence_count = 0

        while not self._stop_event.is_set() or not self._audio_queue.empty():
            try:
                block = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            rms = float(np.sqrt(np.mean(block * block)))
            if rms >= threshold:
                if not speaking:
                    speech_blocks.extend(pre_roll[-3:])
                    speaking = True
                speech_blocks.append(block)
                silence_count = 0
                if len(speech_blocks) >= 35:
                    flush_utterance()
            else:
                if speaking:
                    speech_blocks.append(block)
                    silence_count += 1
                    if silence_count >= 5:
                        flush_utterance()
                else:
                    pre_roll.append(block)
                    if len(pre_roll) > 4:
                        pre_roll.pop(0)

        if speaking and speech_blocks:
            flush_utterance()

    def pop_live_chunks(self) -> list[str]:
        """Забирает только новые распознанные фразы для вставки в текущее поле под курсором."""
        with self._lock:
            chunks = list(self._pending_chunks)
            self._pending_chunks.clear()
            return chunks

    def get_live_text(self) -> str:
        with self._lock:
            return " ".join(self._live_segments).strip()

    def stop_live(self) -> str:
        if not self.is_listening and self._stream is None:
            return self.get_live_text()

        self._stop_event.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=4.0)
            self._worker_thread = None

        self.is_listening = False
        final_text = self.get_live_text()
        print(f"[SpeechRecognizer] Стоп записи -> '{final_text}'", flush=True)
        return final_text

    def transcribe_file(self, audio_path: str | Path, fallback_text: str = "") -> str:
        if self.model is None:
            return fallback_text.strip()

        t0 = time.perf_counter()
        result = self.model.transcribe(str(audio_path))
        text = self._extract_text(result)
        print(f"[SpeechRecognizer] Готово за {time.perf_counter() - t0:.2f} с -> '{text}'", flush=True)
        return text

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        suffix: str = ".wav",
        temp_dir: str | Path | None = None,
        fallback_text: str = "",
    ) -> str:
        if self.model is None:
            return fallback_text.strip()

        dir_path: Path | None = None
        if temp_dir is not None:
            dir_path = Path(temp_dir)
            dir_path.mkdir(parents=True, exist_ok=True)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=suffix, dir=str(dir_path) if dir_path else None, delete=False
            ) as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = Path(tmp_file.name)
            return self.transcribe_file(tmp_path, fallback_text=fallback_text)
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)