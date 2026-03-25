"""
Speech-to-Text Service
======================

Transcribes audio files into timestamped text segments using
faster-whisper (a CTranslate2-based reimplementation of OpenAI Whisper).

Key features:
    - Automatic language detection
    - Word-level and segment-level timestamps
    - Configurable model size (tiny → large-v3)
    - Async-friendly (runs CPU/GPU work in a thread pool)
    - Progress callback support for real-time UI updates
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

from config import settings
from models.schemas import Segment, TranscriptionResult

logger = logging.getLogger(__name__)

# ── Callback type for progress reporting ─────────────────────────────────────
ProgressCallback = Optional[Callable[[float, str], None]]


class STTError(Exception):
    """Raised when speech-to-text transcription fails."""


# ── Module-level model cache ─────────────────────────────────────────────────
# We keep one loaded model at a time to avoid re-loading on every request.
_cached_model: Any = None
_cached_model_name: str | None = None
_model_lock = asyncio.Lock()


# ─────────────────────────────────────────────────────────────────────────────
#  Model Management
# ─────────────────────────────────────────────────────────────────────────────


def _load_model_sync(
    model_size: str,
    device: str = "auto",
    compute_type: str = "int8",
) -> Any:
    """
    Load a faster-whisper model synchronously.

    Parameters
    ----------
    model_size : str
        One of: tiny, base, small, medium, large-v2, large-v3
    device : str
        "auto", "cpu", or "cuda"
    compute_type : str
        "int8", "float16", or "float32"

    Returns
    -------
    WhisperModel
        The loaded model instance.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise STTError(
            "faster-whisper is not installed. Run: pip install faster-whisper"
        ) from exc

    # Resolve device
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    # Adjust compute type for CPU — float16 is not supported on CPU
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"
        logger.info("Switched compute_type to int8 (float16 not supported on CPU)")
    # On GPU, float16 is faster than int8; prefer it when possible
    if device == "cuda" and compute_type == "int8":
        compute_type = "float16"
        logger.info("Using float16 on CUDA for maximum speed")

    cpu_threads = getattr(settings, "WHISPER_CPU_THREADS", 0) or 0

    logger.info(
        "Loading Whisper model: %s (device=%s, compute_type=%s, cpu_threads=%s)",
        model_size,
        device,
        compute_type,
        cpu_threads,
    )

    t0 = time.perf_counter()

    load_kw: dict[str, Any] = dict(
        device=device,
        compute_type=compute_type,
    )
    if cpu_threads > 0:
        load_kw["cpu_threads"] = cpu_threads

    model = WhisperModel(model_size, **load_kw)

    elapsed = time.perf_counter() - t0
    logger.info("Whisper model loaded in %.1f seconds", elapsed)

    return model


async def get_model(
    model_size: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
) -> Any:
    """
    Get or load a faster-whisper model (cached).

    Thread-safe: uses an asyncio lock so only one load can happen at a time.
    If the requested model differs from the cached one, the old model is
    discarded and the new one is loaded.
    """
    global _cached_model, _cached_model_name

    model_size = model_size or settings.WHISPER_MODEL
    device = device or settings.WHISPER_DEVICE
    compute_type = compute_type or settings.WHISPER_COMPUTE_TYPE

    async with _model_lock:
        if _cached_model is not None and _cached_model_name == model_size:
            return _cached_model

        # Release old model
        if _cached_model is not None:
            logger.info(
                "Unloading previous model (%s) to load %s",
                _cached_model_name,
                model_size,
            )
            _cached_model = None
            _cached_model_name = None

        # Load new model in a thread to avoid blocking the event loop
        model = await asyncio.to_thread(
            _load_model_sync, model_size, device, compute_type
        )

        _cached_model = model
        _cached_model_name = model_size

        return model


def is_model_loaded() -> bool:
    """Check whether a Whisper model is currently loaded in memory."""
    return _cached_model is not None


def unload_model() -> None:
    """Explicitly unload the cached model to free memory."""
    global _cached_model, _cached_model_name
    _cached_model = None
    _cached_model_name = None
    logger.info("Whisper model unloaded")


# ─────────────────────────────────────────────────────────────────────────────
#  Public API — Transcription
# ─────────────────────────────────────────────────────────────────────────────


async def transcribe(
    audio_path: str,
    *,
    model_size: str | None = None,
    language: str | None = None,
    beam_size: int | None = None,
    progress_callback: ProgressCallback = None,
) -> TranscriptionResult:
    """
    Transcribe an audio file and return timestamped segments.

    Parameters
    ----------
    audio_path : str
        Path to the audio file (WAV, MP3, M4A, etc.).
    model_size : str, optional
        Override the Whisper model size from config.
    language : str, optional
        Force a specific source language (ISO 639-1 code).
        If None or "auto", the language is auto-detected.
    beam_size : int, optional
        Beam size for decoding. Higher = more accurate but slower.
    progress_callback : callable, optional
        ``callback(percent: float, message: str)`` called as
        transcription progresses.

    Returns
    -------
    TranscriptionResult
        Contains detected language, total duration, and a list of
        Segment objects with start/end times and text.

    Raises
    ------
    STTError
        If transcription fails.
    """
    # Validate input file
    audio_file = Path(audio_path)
    if not audio_file.exists():
        raise STTError(f"Audio file not found: {audio_path}")

    if audio_file.stat().st_size == 0:
        raise STTError(f"Audio file is empty: {audio_path}")

    # Resolve parameters
    language = _resolve_language(language)
    beam_size = beam_size or settings.WHISPER_BEAM_SIZE

    if progress_callback:
        progress_callback(0.0, "กำลังโหลดโมเดล Whisper…")

    # Get the model
    model = await get_model(model_size)

    if progress_callback:
        progress_callback(5.0, "เริ่มถอดเสียง…")

    # Run transcription in a thread (it's CPU/GPU intensive)
    result = await asyncio.to_thread(
        _transcribe_sync,
        model,
        str(audio_file),
        language=language,
        beam_size=beam_size,
        progress_callback=progress_callback,
    )

    if progress_callback:
        progress_callback(
            100.0,
            f"ถอดเสียงเสร็จ: {result.segment_count} เซกเมนต์, ภาษา: {result.language}",
        )

    return result


async def detect_language(audio_path: str) -> tuple[str, float]:
    """
    Detect the spoken language of an audio file.

    Returns
    -------
    tuple[str, float]
        (language_code, probability)
    """
    audio_file = Path(audio_path)
    if not audio_file.exists():
        raise STTError(f"Audio file not found: {audio_path}")

    model = await get_model()

    # faster-whisper can detect language from the first 30s of audio
    def _detect() -> tuple[str, float]:
        from faster_whisper.audio import decode_audio

        audio = decode_audio(str(audio_file))

        # Only use the first 30 seconds
        sample_rate = 16000
        max_samples = 30 * sample_rate
        audio_segment = audio[:max_samples]

        # Detect
        language, language_prob, _ = model.detect_language(audio_segment)
        return language, language_prob

    return await asyncio.to_thread(_detect)


# ─────────────────────────────────────────────────────────────────────────────
#  Synchronous Transcription (runs inside a thread)
# ─────────────────────────────────────────────────────────────────────────────


def _transcribe_sync(
    model: Any,
    audio_path: str,
    *,
    language: str | None = None,
    beam_size: int = 5,
    progress_callback: ProgressCallback = None,
) -> TranscriptionResult:
    """
    Run the actual Whisper transcription (blocking).

    This is called inside asyncio.to_thread() so it won't block the
    event loop.
    """
    t0 = time.perf_counter()

    # VAD and accuracy params from config
    vad_min_silence = getattr(
        settings, "WHISPER_VAD_MIN_SILENCE_MS", 300
    )
    vad_speech_pad = getattr(
        settings, "WHISPER_VAD_SPEECH_PAD_MS", 200
    )
    condition_on_prev = getattr(
        settings, "WHISPER_CONDITION_ON_PREVIOUS_TEXT", True
    )

    transcribe_kw: dict[str, Any] = dict(
        language=language,
        beam_size=beam_size,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=vad_min_silence,
            speech_pad_ms=vad_speech_pad,
        ),
        condition_on_previous_text=condition_on_prev,
    )

    try:
        segments_generator, info = model.transcribe(
            audio_path,
            **transcribe_kw,
        )

        detected_language = info.language
        language_probability = info.language_probability
        total_duration = info.duration

        logger.info(
            "Detected language: %s (prob=%.2f), duration: %.1fs",
            detected_language,
            language_probability,
            total_duration,
        )

        if progress_callback:
            progress_callback(
                10.0,
                f"ตรวจพบภาษา: {detected_language} "
                f"(ความมั่นใจ {language_probability * 100:.0f}%)",
            )

    except Exception as exc:
        raise STTError(f"Whisper transcription failed to start: {exc}") from exc

    # ── Collect segments ─────────────────────────────────────────────────
    collected_segments: list[Segment] = []
    word_count = 0

    try:
        for idx, seg in enumerate(segments_generator):
            text = seg.text.strip()
            if not text:
                continue

            # Count words
            words_in_segment = len(text.split())
            word_count += words_in_segment

            # Build segment
            segment = Segment(
                id=len(collected_segments),
                start=round(seg.start, 3),
                end=round(seg.end, 3),
                text=text,
                confidence=_avg_word_confidence(seg),
            )
            collected_segments.append(segment)

            # Progress estimation based on time position vs total duration
            if progress_callback and total_duration > 0:
                pct = min(10.0 + (seg.end / total_duration) * 85.0, 95.0)
                progress_callback(
                    pct,
                    f"ถอดเสียง… {_format_time(seg.end)} / "
                    f"{_format_time(total_duration)} "
                    f"({len(collected_segments)} เซกเมนต์)",
                )

    except Exception as exc:
        raise STTError(f"Error processing Whisper segments: {exc}") from exc

    elapsed = time.perf_counter() - t0

    logger.info(
        "Transcription complete: %d segments, %d words in %.1fs (%.1fx realtime)",
        len(collected_segments),
        word_count,
        elapsed,
        total_duration / elapsed if elapsed > 0 else 0,
    )

    # ── Merge short segments if appropriate ──────────────────────────────
    merge_min = getattr(settings, "WHISPER_MERGE_MIN_DURATION", 0.5)
    merge_gap = getattr(settings, "WHISPER_MERGE_MAX_GAP", 0.4)
    merge_max = getattr(settings, "WHISPER_MERGE_MAX_DURATION", 18.0)
    merged_segments = _merge_short_segments(
        collected_segments,
        min_duration=merge_min,
        max_gap=merge_gap,
        max_merged_duration=merge_max,
    )

    # Re-index after merge
    for i, seg in enumerate(merged_segments):
        seg.id = i

    logger.info(
        "After merging: %d segments (was %d)",
        len(merged_segments),
        len(collected_segments),
    )

    return TranscriptionResult(
        language=detected_language,
        language_probability=language_probability,
        duration=total_duration,
        segments=merged_segments,
        word_count=word_count,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Post-Processing Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _merge_short_segments(
    segments: list[Segment],
    *,
    min_duration: float = 0.5,
    max_gap: float = 0.3,
    max_merged_duration: float = 15.0,
) -> list[Segment]:
    """
    Merge very short consecutive segments into longer ones.

    This improves translation quality (translating longer sentences is
    usually more accurate) and reduces the number of TTS calls.

    Rules:
    - Merge two adjacent segments if:
        - The gap between them is ≤ max_gap seconds
        - The resulting segment would be ≤ max_merged_duration seconds
        - At least one of them is shorter than min_duration
    """
    if not segments:
        return segments

    merged: list[Segment] = [segments[0].model_copy()]

    for seg in segments[1:]:
        prev = merged[-1]

        gap = seg.start - prev.end
        would_be_duration = seg.end - prev.start

        should_merge = (
            gap <= max_gap
            and would_be_duration <= max_merged_duration
            and (prev.duration < min_duration or seg.duration < min_duration)
        )

        if should_merge:
            # Extend the previous segment
            prev.end = seg.end
            prev.text = prev.text.rstrip() + " " + seg.text.lstrip()
            # Average the confidence scores
            if prev.confidence is not None and seg.confidence is not None:
                prev.confidence = round((prev.confidence + seg.confidence) / 2, 3)
        else:
            merged.append(seg.model_copy())

    return merged


def _avg_word_confidence(segment: Any) -> float | None:
    """
    Compute average word-level confidence for a whisper segment.
    Returns None if word info is not available.
    """
    try:
        words = segment.words
        if not words:
            return None

        total = sum(w.probability for w in words)
        return round(total / len(words), 3)
    except (AttributeError, TypeError):
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  Utility Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _resolve_language(language: str | None) -> str | None:
    """
    Convert a language parameter to the value expected by faster-whisper.
    Returns None for auto-detection.
    """
    if language is None or language.strip().lower() in ("auto", ""):
        return None

    code = language.strip().lower()

    # Map common aliases
    _aliases = {
        "thai": "th",
        "english": "en",
        "chinese": "zh",
        "japanese": "ja",
        "korean": "ko",
        "spanish": "es",
        "french": "fr",
        "german": "de",
        "portuguese": "pt",
        "russian": "ru",
        "arabic": "ar",
        "hindi": "hi",
        "indonesian": "id",
        "malay": "ms",
        "vietnamese": "vi",
    }

    return _aliases.get(code, code)


def _format_time(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total_secs = int(seconds)
    hours = total_secs // 3600
    minutes = (total_secs % 3600) // 60
    secs = total_secs % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_segments_as_srt(segments: list[Segment]) -> str:
    """
    Format a list of segments as an SRT subtitle string.

    Useful for debugging or providing downloadable subtitles.
    """
    lines: list[str] = []

    for seg in segments:
        idx = seg.id + 1
        start_srt = _seconds_to_srt_time(seg.start)
        end_srt = _seconds_to_srt_time(seg.end)

        text = seg.translated_text or seg.text

        lines.append(str(idx))
        lines.append(f"{start_srt} --> {end_srt}")
        lines.append(text)
        lines.append("")  # blank line between entries

    return "\n".join(lines)


def format_segments_as_vtt(segments: list[Segment]) -> str:
    """
    Format a list of segments as a WebVTT subtitle string.
    """
    lines: list[str] = ["WEBVTT", ""]

    for seg in segments:
        start_vtt = _seconds_to_vtt_time(seg.start)
        end_vtt = _seconds_to_vtt_time(seg.end)
        text = seg.translated_text or seg.text

        lines.append(f"{start_vtt} --> {end_vtt}")
        lines.append(text)
        lines.append("")

    return "\n".join(lines)


def _seconds_to_srt_time(seconds: float) -> str:
    """Convert seconds to SRT timestamp format: HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _seconds_to_vtt_time(seconds: float) -> str:
    """Convert seconds to WebVTT timestamp format: HH:MM:SS.mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
