import os
import hashlib
import math
import re
import struct
import time
from pathlib import Path


class TextVectorizer:
    """Подготовка стоматологического текста и векторизация (rubert-tiny2 при load_model=True)."""

    ABBREVIATIONS = {
        "остр": "острый",
        "хр": "хронический",
        "глуб": "глубокий",
        "сред": "средний",
        "кар": "кариес",
        "пульп": "пульпит",
        "пер": "периодонтит",
        "гинг": "гингивит",
        "парод": "пародонтит",
        "ден": "дентина",
    }

    VALID_FDI_TEETH = {
        f"{quadrant}{tooth}"
        for quadrant in range(1, 5)
        for tooth in range(1, 9)
    }

    def __init__(
        self,
        model_name: str = "cointegrated/rubert-tiny2",
        vector_dim: int = 312,
        load_model: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.vector_dim = vector_dim
        self.load_model = load_model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.model = None

        if self.load_model:
            self.load()

    def load(self) -> None:
        """Загружает предобученную модель sentence-transformers в папку на диске L:."""
        from sentence_transformers import SentenceTransformer

        t0 = time.perf_counter()
        target = self.cache_dir if self.cache_dir else "стандартный кэш"
        print(f"[TextVectorizer] Загружаю модель {self.model_name} в {target}...", flush=True)

        kwargs: dict = {}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(self.cache_dir))
            kwargs["cache_folder"] = str(self.cache_dir)

        self.model = SentenceTransformer(self.model_name, **kwargs)
        dim = self.model.get_sentence_embedding_dimension()
        if dim:
            self.vector_dim = int(dim)
        print(
            f"[TextVectorizer] {self.model_name} загружена за {time.perf_counter() - t0:.2f} с (dim={self.vector_dim}).",
            flush=True,
        )

    def extract_tooth_fdi(self, text: str) -> str | None:
        tokens = re.findall(r"\b\d{2}\b", text)
        for token in tokens:
            if token in self.VALID_FDI_TEETH:
                return token
        return None

    def normalize(self, text: str) -> str:
        cleaned = re.sub(r"[^\w\s]", " ", text.lower()).strip()
        words = cleaned.split()
        expanded: list[str] = []
        for word in words:
            if word in self.VALID_FDI_TEETH:
                continue
            expanded.append(self.ABBREVIATIONS.get(word, word))
        return " ".join(expanded)

    def encode(self, text: str) -> list[float]:
        normalized = self.normalize(text)
        if not normalized:
            return [0.0] * self.vector_dim

        if self.model is not None:
            embedding = self.model.encode(normalized, normalize_embeddings=True)
            return [float(val) for val in embedding]

        vector = [0.0] * self.vector_dim
        for token in normalized.split():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.vector_dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign

        norm = math.sqrt(sum(val * val for val in vector))
        if norm > 0.0:
            vector = [round(val / norm, 6) for val in vector]
        return vector

    @staticmethod
    def pack_vector(vector: list[float]) -> bytes:
        return struct.pack(f"{len(vector)}f", *vector)

    @staticmethod
    def unpack_vector(blob: bytes) -> list[float]:
        count = len(blob) // 4
        return list(struct.unpack(f"{count}f", blob))

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        if len(vec_a) != len(vec_b) or not vec_a:
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return round(dot / (norm_a * norm_b), 6)