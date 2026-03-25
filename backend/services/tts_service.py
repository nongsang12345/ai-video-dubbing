"""
Text-to-Speech Service
======================

Generates speech audio from text using Microsoft Edge TTS (edge-tts).

Key features:
    - High-quality neural voices for Thai and many other languages
    - Async-native (edge-tts is built on asyncio)
    - Per-segment synthesis with individual audio files
    - Configurable voice, rate, volume, and pitch
    - Batch synthesis for multiple segments
    - Voice listing and validation
    - Progress callback support for real-time UI updates
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Optional

from config import TEMP_DIR, settings
from models.schemas import Segment

logger = logging.getLogger(__name__)

# ── Callback type for progress reporting ─────────────────────────────────────
ProgressCallback = Optional[Callable[[float, str], None]]


async def _run_subprocess(cmd: list[str], *, timeout: int = 60) -> tuple[int, bytes, bytes]:
    """
    Run a subprocess in a thread to avoid asyncio.create_subprocess_exec
    NotImplementedError on Windows (e.g. Python 3.14).
    Returns (returncode, stdout, stderr).
    """
    def _run() -> tuple[int, bytes, bytes]:
        result = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return result.returncode, result.stdout, result.stderr

    return await asyncio.to_thread(_run)


class TTSError(Exception):
    """Raised when text-to-speech synthesis fails."""


# ── Voice cache ──────────────────────────────────────────────────────────────
_voices_cache: list[dict[str, Any]] | None = None
_voices_cache_lock = asyncio.Lock()


# ─────────────────────────────────────────────────────────────────────────────
#  Voice Management
# ─────────────────────────────────────────────────────────────────────────────


async def list_voices(*, language: str | None = None) -> list[dict[str, Any]]:
    """
    List all available Edge TTS voices, optionally filtered by language.

    Parameters
    ----------
    language : str, optional
        ISO 639-1 language code (e.g. "th", "en", "ja").
        If provided, only voices matching that language are returned.

    Returns
    -------
    list[dict]
        Each dict contains: ShortName, FriendlyName, Gender, Locale, etc.
    """
    global _voices_cache

    async with _voices_cache_lock:
        if _voices_cache is None:
            try:
                import edge_tts

                _voices_cache = await edge_tts.list_voices()
                logger.info("Loaded %d Edge TTS voices", len(_voices_cache))
            except Exception as exc:
                raise TTSError(f"Failed to list Edge TTS voices: {exc}") from exc

    voices = _voices_cache or []

    if language:
        lang_lower = language.lower().strip()
        filtered = []
        for v in voices:
            locale = v.get("Locale", "").lower()
            short = v.get("ShortName", "").lower()
            # Match "th" against "th-TH", "th-TH-PremwadeeNeural", etc.
            if locale.startswith(lang_lower) or short.startswith(lang_lower):
                filtered.append(v)
        return filtered

    return voices


async def validate_voice(voice_id: str) -> bool:
    """
    Check whether a voice ID is valid and available.

    Parameters
    ----------
    voice_id : str
        The Edge TTS voice short name, e.g. "th-TH-PremwadeeNeural".

    Returns
    -------
    bool
        True if the voice exists.
    """
    voices = await list_voices()
    valid_ids = {v.get("ShortName", "") for v in voices}
    return voice_id in valid_ids


async def get_voice_info(voice_id: str) -> dict[str, Any] | None:
    """
    Get detailed information about a specific voice.

    Returns None if the voice is not found.
    """
    voices = await list_voices()
    for v in voices:
        if v.get("ShortName") == voice_id:
            return v
    return None


def get_default_voice_for_lang(lang_code: str) -> str:
    """
    Return the default TTS voice ID for a given language code.

    Falls back to the configured default if no match is found.
    """
    # Check our configured voice map first
    voices_for_lang = settings.get_voices_for_lang(lang_code)
    if voices_for_lang:
        # Return the first configured voice for this language
        return next(iter(voices_for_lang))

    # Language -> default voice mapping for common languages
    _defaults: dict[str, str] = {
        "th": "th-TH-PremwadeeNeural",
        "en": "en-US-JennyNeural",
        "ja": "ja-JP-NanamiNeural",
        "ko": "ko-KR-SunHiNeural",
        "zh": "zh-CN-XiaoxiaoNeural",
        "es": "es-ES-ElviraNeural",
        "fr": "fr-FR-DeniseNeural",
        "de": "de-DE-KatjaNeural",
        "pt": "pt-BR-FranciscaNeural",
        "ru": "ru-RU-SvetlanaNeural",
        "ar": "ar-SA-ZariyahNeural",
        "hi": "hi-IN-SwaraNeural",
        "id": "id-ID-GadisNeural",
        "ms": "ms-MY-YasminNeural",
        "vi": "vi-VN-HoaiMyNeural",
    }

    return _defaults.get(lang_code, settings.DEFAULT_TTS_VOICE)


# ─────────────────────────────────────────────────────────────────────────────
#  Single Segment Synthesis
# ─────────────────────────────────────────────────────────────────────────────


async def synthesize_segment(
    text: str,
    output_path: str,
    *,
    voice: str | None = None,
    rate: str | None = None,
    volume: str | None = None,
    pitch: str | None = None,
) -> str:
    """
    Synthesize a single text segment into an audio file.

    Parameters
    ----------
    text : str
        The text to convert to speech.
    output_path : str
        Where to save the generated audio (MP3 format).
    voice : str, optional
        Edge TTS voice ID. Defaults to the configured default.
    rate : str, optional
        Speech rate adjustment, e.g. "+20%", "-10%", "+0%".
    volume : str, optional
        Volume adjustment, e.g. "+0%", "-20%".
    pitch : str, optional
        Pitch adjustment, e.g. "+0Hz", "-5Hz".

    Returns
    -------
    str
        Path to the generated audio file.

    Raises
    ------
    TTSError
        If synthesis fails.
    """
    if not text or not text.strip():
        raise TTSError("Cannot synthesize empty text")

    voice = voice or settings.DEFAULT_TTS_VOICE
    rate = rate or settings.TTS_RATE
    volume = volume or settings.TTS_VOLUME
    pitch = pitch or settings.TTS_PITCH

    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    text = text.strip()

    logger.debug(
        "Synthesizing segment: voice=%s, rate=%s, text=%.60s...",
        voice,
        rate,
        text,
    )

    try:
        import edge_tts

        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate,
            volume=volume,
            pitch=pitch,
        )

        await communicate.save(output_path)

    except Exception as exc:
        raise TTSError(f"Edge TTS synthesis failed for voice '{voice}': {exc}") from exc

    # Verify output
    out = Path(output_path)
    if not out.exists():
        raise TTSError(f"TTS output file was not created: {output_path}")

    file_size = out.stat().st_size
    if file_size == 0:
        raise TTSError(f"TTS output file is empty: {output_path}")

    logger.debug("Synthesized: %s (%d bytes)", output_path, file_size)

    return output_path


async def synthesize_segment_with_subtitles(
    text: str,
    output_audio_path: str,
    output_subs_path: str,
    *,
    voice: str | None = None,
    rate: str | None = None,
    volume: str | None = None,
    pitch: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Synthesize text and also capture word-level timing (SubMaker).

    Returns the audio path and a list of word timing dicts:
        [{"offset": float_seconds, "text": "word"}, ...]

    Useful for generating karaoke-style subtitles.
    """
    if not text or not text.strip():
        raise TTSError("Cannot synthesize empty text")

    voice = voice or settings.DEFAULT_TTS_VOICE
    rate = rate or settings.TTS_RATE
    volume = volume or settings.TTS_VOLUME
    pitch = pitch or settings.TTS_PITCH

    Path(output_audio_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_subs_path).parent.mkdir(parents=True, exist_ok=True)

    text = text.strip()

    try:
        import edge_tts

        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate,
            volume=volume,
            pitch=pitch,
        )

        submaker = edge_tts.SubMaker()
        word_timings: list[dict[str, Any]] = []

        with open(output_audio_path, "wb") as audio_file:
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_file.write(chunk["data"])
                elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                    submaker.feed(chunk)

                    offset_raw = chunk.get("offset", 0)
                    duration_raw = chunk.get("duration", 0)
                    word_text = chunk.get("text", "")

                    # edge-tts v7+ returns offset/duration as floats
                    # in seconds; older versions used 100-ns int units.
                    if isinstance(offset_raw, int) and offset_raw > 1_000_000:
                        # Legacy 100-ns units → convert to seconds
                        offset_sec = offset_raw / 10_000_000
                        duration_sec = duration_raw / 10_000_000
                    else:
                        offset_sec = float(offset_raw)
                        duration_sec = float(duration_raw)

                    word_timings.append(
                        {
                            "offset": offset_sec,
                            "duration": duration_sec,
                            "text": word_text,
                        }
                    )

        # Save subtitles (SRT format)
        # edge-tts v7 uses get_srt(); older versions used generate_subs()
        if hasattr(submaker, "get_srt"):
            subs_content = submaker.get_srt()
        else:
            subs_content = submaker.generate_subs()
        with open(output_subs_path, "w", encoding="utf-8") as f:
            f.write(subs_content or "")

    except Exception as exc:
        raise TTSError(f"Edge TTS synthesis with subtitles failed: {exc}") from exc

    return output_audio_path, word_timings


# ─────────────────────────────────────────────────────────────────────────────
#  Batch Synthesis (Multiple Segments)
# ─────────────────────────────────────────────────────────────────────────────


async def synthesize_segments(
    segments: list[Segment],
    *,
    output_dir: str | None = None,
    job_id: str | None = None,
    voice: str | None = None,
    rate: str | None = None,
    volume: str | None = None,
    pitch: str | None = None,
    max_concurrent: int = 3,
    progress_callback: ProgressCallback = None,
) -> list[str]:
    """
    Synthesize TTS audio for a list of text segments.

    Each segment's ``translated_text`` (or ``text`` as fallback) is
    converted to speech. The resulting audio files are saved in
    ``output_dir`` with filenames like ``tts_000.mp3``, ``tts_001.mp3``, etc.

    Parameters
    ----------
    segments : list[Segment]
        Segments to synthesize. Uses ``translated_text`` if available,
        otherwise falls back to ``text``.
    output_dir : str, optional
        Directory where TTS audio files are saved.
        Defaults to ``TEMP_DIR / job_id / tts``.
    job_id : str, optional
        Job identifier for organizing temp files.
    voice : str, optional
        Edge TTS voice ID to use for all segments.
    rate : str, optional
        Speech rate adjustment.
    volume : str, optional
        Volume adjustment.
    pitch : str, optional
        Pitch adjustment.
    max_concurrent : int
        Maximum number of TTS calls to run in parallel.
        Be cautious: too many parallel requests may cause rate limiting.
    progress_callback : callable, optional
        ``callback(percent, message)`` for progress updates.

    Returns
    -------
    list[str]
        Ordered list of paths to the generated audio files.
        The list has the same length as ``segments``.

    Raises
    ------
    TTSError
        If synthesis fails for any segment.
    """
    if not segments:
        return []

    # Determine output directory
    if output_dir is None:
        out_dir = TEMP_DIR / (job_id or "default") / "tts"
    else:
        out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    voice = voice or settings.DEFAULT_TTS_VOICE
    rate = rate or settings.TTS_RATE
    volume = volume or settings.TTS_VOLUME
    pitch = pitch or settings.TTS_PITCH

    total = len(segments)
    output_paths: list[str | None] = [None] * total
    errors: list[tuple[int, str]] = []

    if progress_callback:
        progress_callback(0.0, f"กำลังเริ่มสร้างเสียงพากย์ ({total} เซกเมนต์)…")

    logger.info(
        "Starting batch TTS: %d segments, voice=%s, concurrency=%d",
        total,
        voice,
        max_concurrent,
    )

    t0 = time.perf_counter()

    # Semaphore to limit concurrency
    semaphore = asyncio.Semaphore(max_concurrent)
    completed = 0

    async def _synth_one(idx: int, segment: Segment) -> None:
        nonlocal completed

        text = segment.translated_text or segment.text
        if not text or not text.strip():
            # Generate silence for empty segments
            output_path = str(out_dir / f"tts_{idx:04d}_silence.mp3")
            await _generate_silence_mp3(output_path, duration=segment.duration)
            output_paths[idx] = output_path
            completed += 1
            return

        output_path = str(out_dir / f"tts_{idx:04d}.mp3")

        async with semaphore:
            try:
                await synthesize_segment(
                    text,
                    output_path,
                    voice=voice,
                    rate=rate,
                    volume=volume,
                    pitch=pitch,
                )
                output_paths[idx] = output_path

            except TTSError as exc:
                logger.warning(
                    "TTS failed for segment %d: %s — generating silence",
                    idx,
                    exc,
                )
                errors.append((idx, str(exc)))

                # Fallback: generate silence for the segment duration
                silence_path = str(out_dir / f"tts_{idx:04d}_silence.mp3")
                try:
                    await _generate_silence_mp3(silence_path, duration=segment.duration)
                    output_paths[idx] = silence_path
                except Exception:
                    output_paths[idx] = None

            finally:
                completed += 1
                if progress_callback:
                    pct = (completed / total) * 100.0
                    progress_callback(
                        pct,
                        f"สร้างเสียงพากย์… {completed}/{total} เซกเมนต์",
                    )

    # Launch all tasks
    tasks = [
        asyncio.create_task(_synth_one(idx, seg)) for idx, seg in enumerate(segments)
    ]
    await asyncio.gather(*tasks, return_exceptions=True)

    elapsed = time.perf_counter() - t0

    # Check for None entries (catastrophic failures)
    result_paths: list[str] = []
    for idx, path in enumerate(output_paths):
        if path is None:
            raise TTSError(
                f"TTS synthesis failed completely for segment {idx} "
                f"and no fallback was available."
            )
        result_paths.append(path)

    if errors:
        logger.warning(
            "TTS completed with %d errors out of %d segments",
            len(errors),
            total,
        )

    logger.info(
        "Batch TTS complete: %d segments in %.1f seconds (%.2f s/segment)",
        total,
        elapsed,
        elapsed / total if total > 0 else 0,
    )

    if progress_callback:
        progress_callback(
            100.0,
            f"สร้างเสียงพากย์เสร็จ: {total} เซกเมนต์ ({elapsed:.1f}s)",
        )

    return result_paths


# ─────────────────────────────────────────────────────────────────────────────
#  Utility: Estimate TTS Duration
# ─────────────────────────────────────────────────────────────────────────────


def estimate_speech_duration(
    text: str,
    lang: str = "th",
    rate: str = "+0%",
) -> float:
    """
    Rough estimation of how long a TTS utterance will be, in seconds.

    This is a heuristic and won't be perfectly accurate, but it's
    useful for pre-planning audio alignment before actual synthesis.

    Parameters
    ----------
    text : str
        The text to estimate duration for.
    lang : str
        Language code (affects characters-per-second estimate).
    rate : str
        Rate adjustment string (e.g. "+20%", "-10%").

    Returns
    -------
    float
        Estimated duration in seconds.
    """
    if not text or not text.strip():
        return 0.0

    text = text.strip()

    # Approximate characters-per-second for different languages
    _cps: dict[str, float] = {
        "th": 8.0,  # Thai is somewhat slower per character
        "en": 14.0,
        "ja": 7.0,
        "zh": 6.0,
        "ko": 8.0,
        "es": 14.0,
        "fr": 14.0,
        "de": 14.0,
        "pt": 14.0,
        "ru": 12.0,
        "ar": 10.0,
        "hi": 10.0,
        "id": 13.0,
        "ms": 13.0,
        "vi": 10.0,
    }

    cps = _cps.get(lang, 12.0)

    # Parse rate adjustment
    rate_factor = 1.0
    try:
        rate_str = rate.strip().replace("%", "")
        rate_pct = float(rate_str)
        rate_factor = 1.0 + (rate_pct / 100.0)
        if rate_factor <= 0:
            rate_factor = 1.0
    except (ValueError, AttributeError):
        pass

    char_count = len(text)
    base_duration = char_count / cps

    # Adjust for rate
    adjusted_duration = base_duration / rate_factor

    # Add a small buffer for natural pauses
    adjusted_duration += 0.2

    return max(adjusted_duration, 0.3)


# ─────────────────────────────────────────────────────────────────────────────
#  Internal Helpers
# ─────────────────────────────────────────────────────────────────────────────


async def _generate_silence_mp3(
    output_path: str,
    duration: float = 1.0,
) -> str:
    """
    Generate a silent MP3 file of the given duration using FFmpeg.

    Used as a fallback when TTS synthesis fails for a segment.
    """
    if duration <= 0:
        duration = 0.5  # minimum silence

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        settings.FFMPEG_PATH,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r=24000:cl=mono",
        "-t",
        f"{duration:.3f}",
        "-c:a",
        "libmp3lame",
        "-q:a",
        "9",  # low quality is fine for silence
        output_path,
    ]

    returncode, _, stderr = await _run_subprocess(cmd)

    if returncode != 0:
        logger.warning(
            "Failed to generate silence MP3 (code %d): %s",
            returncode,
            stderr.decode(errors="replace")[-500:],
        )
        # As an absolute last resort, create a tiny empty file
        Path(output_path).write_bytes(b"")

    return output_path


async def get_tts_audio_duration(audio_path: str) -> float:
    """
    Get the duration of a TTS-generated audio file using FFprobe.

    Parameters
    ----------
    audio_path : str
        Path to the audio file.

    Returns
    -------
    float
        Duration in seconds.
    """
    import json as json_mod

    cmd = [
        settings.FFPROBE_PATH,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        audio_path,
    ]

    returncode, stdout, _ = await _run_subprocess(cmd, timeout=10)

    if returncode != 0:
        logger.warning("ffprobe failed for %s, returning 0 duration", audio_path)
        return 0.0

    try:
        data = json_mod.loads(stdout.decode())
        return float(data.get("format", {}).get("duration", 0))
    except (json_mod.JSONDecodeError, ValueError, TypeError):
        return 0.0
