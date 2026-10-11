from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import settings


logger = logging.getLogger("ry.embedding")

EMBEDDING_DIM = int(settings.embedding_dim or 512)
ENABLE_REAL_EMBEDDING = bool(settings.enable_real_embedding)
TEXT_EMBEDDING_MODEL = settings.text_embedding_model
IMAGE_EMBEDDING_MODEL = settings.image_embedding_model

_clip_model: Any = None
_clip_processor: Any = None
_clip_device: str | None = None


def _fit_dim(values: list[float], dim: int = EMBEDDING_DIM) -> list[float]:
    arr = [float(x or 0.0) for x in values]
    if len(arr) < dim:
        arr.extend([0.0] * (dim - len(arr)))
    return arr[:dim]


def normalize_vector(values: Any, dim: int = EMBEDDING_DIM) -> list[float]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size != dim:
        arr = np.asarray(_fit_dim(arr.tolist(), dim), dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.astype("float32").tolist()


def _embedding_device() -> str:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _load_clip() -> tuple[Any, Any, str]:
    if not ENABLE_REAL_EMBEDDING:
        raise RuntimeError("Real embedding is disabled.")
    global _clip_model, _clip_processor, _clip_device
    if _clip_model is not None and _clip_processor is not None and _clip_device:
        return _clip_model, _clip_processor, _clip_device
    try:
        from transformers import CLIPModel, CLIPProcessor  # type: ignore

        device = _embedding_device()
        model = CLIPModel.from_pretrained(IMAGE_EMBEDDING_MODEL).to(device)
        processor = CLIPProcessor.from_pretrained(IMAGE_EMBEDDING_MODEL)
        model.eval()
        _clip_model = model
        _clip_processor = processor
        _clip_device = device
        logger.info(
            "[Embedding] enable_real_embedding=%s image_embedding_model=%s text_embedding_model=%s embedding_dim=%s device=%s",
            ENABLE_REAL_EMBEDDING,
            IMAGE_EMBEDDING_MODEL,
            TEXT_EMBEDDING_MODEL,
            EMBEDDING_DIM,
            device,
        )
        return model, processor, device
    except Exception as exc:
        raise RuntimeError("Real embedding is enabled but CLIP model failed to load.") from exc


def embedding_runtime_info(load_model: bool = False) -> dict[str, Any]:
    device = _clip_device or _embedding_device()
    if load_model and ENABLE_REAL_EMBEDDING:
        _, _, device = _load_clip()
    return {
        "enable_real_embedding": ENABLE_REAL_EMBEDDING,
        "image_embedding_model": IMAGE_EMBEDDING_MODEL,
        "text_embedding_model": TEXT_EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "device": device,
    }


def deterministic_vector(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    seed = hashlib.sha256((text or "threshold-jag").encode("utf-8")).digest()
    values: list[float] = []
    counter = 0
    while len(values) < dim:
        block = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        values.extend(((b / 127.5) - 1.0) for b in block)
        counter += 1
    return values[:dim]


def embed_text(text: str) -> tuple[list[float], str]:
    if ENABLE_REAL_EMBEDDING:
        model, processor, device = _load_clip()
        import torch  # type: ignore

        inputs = processor(text=[text or ""], return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            features = model.get_text_features(**inputs)
        return normalize_vector(features[0].detach().cpu().numpy()), TEXT_EMBEDDING_MODEL
    return deterministic_vector(text), "deterministic-fallback"


def embed_image(image_path: str) -> tuple[list[float], str]:
    path = Path(image_path)
    if ENABLE_REAL_EMBEDDING:
        if not path.exists():
            raise FileNotFoundError(f"Image file not found for real embedding: {image_path}")
        model, processor, device = _load_clip()
        from PIL import Image  # type: ignore
        import torch  # type: ignore

        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            features = model.get_image_features(**inputs)
        return normalize_vector(features[0].detach().cpu().numpy()), IMAGE_EMBEDDING_MODEL
    return deterministic_vector(f"{path.name} {image_path}"), "deterministic-fallback"


def embed_image_text_batch(items: list[tuple[str, str]]) -> list[tuple[list[float], str]]:
    """Generate fused CLIP vectors for a batch of image/text pairs."""
    if not items:
        return []
    if not ENABLE_REAL_EMBEDDING:
        return [(deterministic_vector(f"{Path(path).name} {path} {text}"), "deterministic-fallback") for path, text in items]
    model, processor, device = _load_clip()
    from PIL import Image  # type: ignore
    import torch  # type: ignore

    images = []
    try:
        for path, _ in items:
            images.append(Image.open(path).convert("RGB"))
        image_inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
        texts = [text or "" for _, text in items]
        text_inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.inference_mode():
            image_features = torch.nn.functional.normalize(model.get_image_features(**image_inputs), dim=-1)
            text_features = torch.nn.functional.normalize(model.get_text_features(**text_inputs), dim=-1)
            fused = torch.nn.functional.normalize((image_features + text_features) / 2, dim=-1)
        vectors = fused.detach().cpu().numpy().astype("float32").tolist()
        return [(normalize_vector(vector), f"{IMAGE_EMBEDDING_MODEL}+text_fused") for vector in vectors]
    finally:
        for image in images:
            image.close()


def embed_query(query: str, target_modality: str = "multimodal") -> tuple[list[float], str]:
    return embed_text(query or "")


def fuse_vectors(vectors: list[list[float] | None]) -> list[float]:
    valid = [np.asarray(v, dtype=np.float32).reshape(-1) for v in vectors if isinstance(v, list) and v]
    if not valid:
        return []
    dims = {int(v.shape[0]) for v in valid}
    if len(dims) != 1:
        raise ValueError(f"Cannot fuse vectors with different dimensions: {sorted(dims)}")
    return normalize_vector(np.mean(valid, axis=0), valid[0].shape[0])


def embed_multimodal(
    data_type: str,
    text: str,
    image_path: str = "",
    audio_path: str = "",
    video_path: str = "",
    title_frame_path: str = "",
) -> tuple[list[float], str]:
    kind = (data_type or "text").lower()
    if kind == "image" and image_path:
        image_vector, image_model = embed_image(image_path)
        text_vector, _ = embed_text(text) if text else ([], "")
        fused = fuse_vectors([image_vector, text_vector]) if text_vector else image_vector
        return fused, f"{image_model}+text_fused" if text_vector else image_model
    if kind == "video":
        frame = Path(title_frame_path) if title_frame_path else Path("")
        return embed_image(str(frame)) if frame.exists() else embed_text(text or Path(video_path).name)
    if kind == "audio":
        return embed_text(f"{text} {Path(audio_path).name}")
    return embed_text(text)


def make_embedding_preview(vector: list[float], size: int = 64) -> list[float]:
    arr = [float(x or 0.0) for x in (vector or [])[:size]]
    if not arr:
        return []
    max_abs = max(abs(x) for x in arr) or 1.0
    return [max(-1.0, min(1.0, x / max_abs)) for x in arr]


def _public_upload_path(path: Path) -> str:
    parts = list(path.parts)
    if "uploads" in parts:
        idx = parts.index("uploads")
        return "/" + "/".join(parts[idx:])
    return str(path)


def make_thumbnail(image_path: Path, output_dir: Path) -> str:
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        from PIL import Image  # type: ignore

        img = Image.open(image_path).convert("RGB")
        img.thumbnail((160, 160))
        out = output_dir / f"{image_path.stem}_thumb.jpg"
        canvas = Image.new("RGB", (160, 160), (248, 250, 252))
        x = (160 - img.width) // 2
        y = (160 - img.height) // 2
        canvas.paste(img, (x, y))
        canvas.save(out, "JPEG", quality=86)
        return _public_upload_path(out)
    except Exception:
        return _public_upload_path(image_path)


def make_audio_wave_preview(audio_path: str) -> list[float]:
    seed = hashlib.sha256((audio_path or "audio").encode("utf-8")).digest()
    values = []
    for i in range(64):
        amp = (seed[i % len(seed)] / 255.0) * 0.9
        values.append(math.sin(i / 4.0) * amp)
    return values


def extract_video_frame(video_path: Path, frame_dir: Path) -> str:
    frame_dir.mkdir(parents=True, exist_ok=True)
    out = frame_dir / f"{video_path.stem}_frame.jpg"
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
        ok, frame = cap.read()
        cap.release()
        if ok:
            cv2.imwrite(str(out), frame)
            return _public_upload_path(out)
    except Exception:
        pass
    try:
        from moviepy.editor import VideoFileClip  # type: ignore

        clip = VideoFileClip(str(video_path))
        t = min(max(clip.duration / 2, 0), clip.duration)
        clip.save_frame(str(out), t=t)
        clip.close()
        return _public_upload_path(out)
    except Exception:
        return ""
