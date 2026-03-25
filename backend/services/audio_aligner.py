"""
Audio Aligner Service
=====================

Aligns the duration of TTS-generated audio segments to match the
timing of the original video segments.

When a TTS segment is shorter or longer than the original time slot,
this service uses FFmpeg's atempo filter to speed up or slow down
the audio so it fits precisely into the available window.

Key features:
    - Speed up / slow down individual audio segments to match target duration
    - Chain multiple atempo filters when the ratio exceeds FFmpeg's 0.5–2.0 range
    - Generate silence padding when needed
    - Concatenate all aligned segments into a single continuous audio track
    - Crossfade between segments for smoother transitions
    - Progress callback support for real-time UI updates
    - Async-friendly (runs FFmpeg in subprocesses)
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

from config import TEMP_DIR, get_ffmpeg_threads_args, settings
from models.schemas import Segment

logger = logging.getLogger(__name__)

# ── Callback type for progress reporting ─────────────────────────────────────
ProgressCallback = Optional[Callable[[float, str], None]]


async def _run_subprocess(cmd: list[str], *, timeout: int = 300) -> tuple[int, bytes, bytes]:
    """
    Run a subprocess in a thread to avoid asyncio.create_subprocess_exec
    NotImplementedError on Windows (e.g. Python 3.14 / SelectorEventLoop).
    Returns (returncode, stdout, stderr).
    """
    def _run() -> tuple[int, bytes, bytes]:
        result = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return result.returncode, result.stdout, result.stderr

    return await asyncio.to_thread(_run)


class AudioAlignmentError(Exception):
    """Raised when audio alignment fails."""


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────


async def align_segment(
    tts_audio_path: str,
    target_duration: float,
    output_path: str,
    *,
    min_tempo: float | None = None,
    max_tempo: float | None = None,
) -> str:
    """
    Adjust the speed of a TTS audio file so its duration matches
    *target_duration* seconds.

    Uses FFmpeg's ``atempo`` filter.  When the required tempo ratio
    falls outside the 0.5–2.0 range supported by a single atempo
    instance, multiple filters are chained automatically.

    Parameters
    ----------
    tts_audio_path : str
        Path to the TTS-generated audio file (MP3, WAV, etc.).
    target_duration : float
        Desired output duration in seconds.
    output_path : str
        Where to write the time-stretched audio.
    min_tempo : float, optional
        Minimum allowed tempo factor.  Defaults to ``settings.ATEMPO_MIN``.
    max_tempo : float, optional
        Maximum allowed tempo factor.  Defaults to ``settings.ATEMPO_MAX``.

    Returns
    -------
    str
        Path to the aligned audio file.

    Raises
    ------
    AudioAlignmentError
        If alignment fails.
    """
    if target_duration <= 0:
        raise AudioAlignmentError(
            f"Target duration must be positive, got {target_duration:.3f}s"
        )

    min_tempo = min_tempo if min_tempo is not None else settings.ATEMPO_MIN
    max_tempo = max_tempo if max_tempo is not None else settings.ATEMPO_MAX

    # Get the current duration of the TTS audio
    tts_duration = await _get_audio_duration(tts_audio_path)

    if tts_duration <= 0:
        logger.warning(
            "TTS audio has zero or negative duration (%.3fs): %s — "
            "generating silence instead.",
            tts_duration,
            tts_audio_path,
        )
        return await generate_silence(output_path, target_duration)

    # Calculate the tempo ratio needed
    # tempo > 1.0 = speed up (TTS is too long)
    # tempo < 1.0 = slow down (TTS is too short)
    tempo_ratio = tts_duration / target_duration

    logger.debug(
        "Aligning segment: tts_duration=%.3fs, target=%.3fs, tempo_ratio=%.3f",
        tts_duration,
        target_duration,
        tempo_ratio,
    )

    # If the ratio is very close to 1.0, skip processing
    if 0.98 <= tempo_ratio <= 1.02:
        logger.debug(
            "Tempo ratio %.3f is close enough to 1.0; copying file as-is.",
            tempo_ratio,
        )
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        await _copy_file(tts_audio_path, output_path)
        return output_path

    # When tempo is outside range: use pad/trim for better accuracy
    use_pad = getattr(settings, "ATEMPO_USE_PAD_WHEN_UNDER", True)
    use_trim = getattr(settings, "ATEMPO_USE_TRIM_WHEN_OVER", True)

    if tempo_ratio < min_tempo and use_pad:
        # TTS too short: use padding instead of extreme slowdown
        logger.debug(
            "Tempo %.3f < min; using padding instead of atempo",
            tempo_ratio,
        )
        return await pad_segment_with_silence(
            tts_audio_path,
            target_duration,
            output_path,
            pad_position="end",
            sample_rate=24000,
            channels=1,
        )
    if tempo_ratio > max_tempo and use_trim:
        # TTS too long: trim to fit instead of extreme speedup
        logger.debug(
            "Tempo %.3f > max; using trim instead of atempo",
            tempo_ratio,
        )
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            settings.FFMPEG_PATH,
            *get_ffmpeg_threads_args(),
            "-y",
            "-i",
            tts_audio_path,
            "-t",
            f"{target_duration:.4f}",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            output_path,
        ]
        returncode, _, stderr = await _run_subprocess(cmd)
        if returncode != 0:
            raise AudioAlignmentError(
                f"FFmpeg trim failed (code {returncode}): "
                f"{stderr.decode(errors='replace')[-500:]}"
            )
        return output_path

    # Clamp if still outside (fallback)
    clamped_ratio = _clamp(tempo_ratio, min_tempo, max_tempo)
    if clamped_ratio != tempo_ratio:
        logger.info(
            "Tempo ratio %.3f clamped to %.3f (min=%.2f, max=%.2f).",
            tempo_ratio,
            clamped_ratio,
            min_tempo,
            max_tempo,
        )
        tempo_ratio = clamped_ratio

    # Build the atempo filter chain
    atempo_filters = _build_atempo_chain(tempo_ratio)
    filter_str = ",".join(atempo_filters)

    logger.debug("atempo filter chain: %s", filter_str)

    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Build and run FFmpeg command
    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-i",
        tts_audio_path,
        "-af",
        filter_str,
        "-vn",
        output_path,
    ]

    returncode, _, stderr = await _run_subprocess(cmd)

    if returncode != 0:
        stderr_text = stderr.decode(errors="replace")[-1000:]
        raise AudioAlignmentError(
            f"FFmpeg atempo failed (code {returncode}):\n{stderr_text}"
        )

    # Verify output
    out = Path(output_path)
    if not out.exists() or out.stat().st_size == 0:
        raise AudioAlignmentError(
            f"Aligned audio file is missing or empty: {output_path}"
        )

    # Log the actual achieved duration
    actual_duration = await _get_audio_duration(output_path)
    drift = abs(actual_duration - target_duration)
    if drift > 0.5:
        logger.warning(
            "Aligned segment duration drift: target=%.3fs, actual=%.3fs, drift=%.3fs",
            target_duration,
            actual_duration,
            drift,
        )
    else:
        logger.debug(
            "Aligned segment: target=%.3fs, actual=%.3fs, drift=%.3fs",
            target_duration,
            actual_duration,
            drift,
        )

    return output_path


async def align_all_segments(
    segments: list[Segment],
    tts_audio_paths: list[str],
    *,
    output_dir: str | None = None,
    job_id: str | None = None,
    progress_callback: ProgressCallback = None,
) -> list[str]:
    """
    Align all TTS audio segments to their corresponding original durations.

    Parameters
    ----------
    segments : list[Segment]
        The original segments with start/end timestamps.
    tts_audio_paths : list[str]
        Paths to the TTS audio files, one per segment.
        Must have the same length as *segments*.
    output_dir : str, optional
        Directory for aligned audio files.
        Defaults to ``TEMP_DIR / job_id / aligned``.
    job_id : str, optional
        Job identifier for organising temp files.
    progress_callback : callable, optional
        ``callback(percent, message)`` for progress updates.

    Returns
    -------
    list[str]
        Paths to the aligned audio files (same order as input).

    Raises
    ------
    AudioAlignmentError
        If alignment fails for any segment.
    ValueError
        If segments and tts_audio_paths have different lengths.
    """
    if len(segments) != len(tts_audio_paths):
        raise ValueError(
            f"Mismatch: {len(segments)} segments but "
            f"{len(tts_audio_paths)} TTS audio files."
        )

    if not segments:
        return []

    # Determine output directory
    if output_dir is None:
        out_dir = TEMP_DIR / (job_id or "default") / "aligned"
    else:
        out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(segments)
    max_parallel = max(1, getattr(settings, "ALIGNMENT_PARALLEL_SEGMENTS", 1))
    semaphore = asyncio.Semaphore(max_parallel)
    aligned_paths: list[str | None] = [None] * total
    completed = 0

    if progress_callback:
        progress_callback(0.0, f"เริ่มปรับความยาวเสียง ({total} เซกเมนต์)…")

    logger.info(
        "Starting audio alignment for %d segments (parallel=%d)",
        total,
        max_parallel,
    )

    async def _align_one(idx: int, segment: Segment, tts_path: str) -> None:
        nonlocal completed

        target_duration = segment.end - segment.start
        output_path = str(out_dir / f"aligned_{idx:04d}.wav")

        async with semaphore:
            try:
                if target_duration <= 0:
                    silence_path = str(out_dir / f"aligned_{idx:04d}_silence.wav")
                    await generate_silence(silence_path, 0.1)
                    aligned_paths[idx] = silence_path
                else:
                    await align_segment(
                        tts_audio_path=tts_path,
                        target_duration=target_duration,
                        output_path=output_path,
                    )
                    aligned_paths[idx] = output_path
            except AudioAlignmentError as exc:
                logger.warning(
                    "Alignment failed for segment %d (%s); fallback to silence: %s",
                    idx,
                    tts_path,
                    exc,
                )
                silence_path = str(out_dir / f"aligned_{idx:04d}_silence.wav")
                await generate_silence(silence_path, max(0.1, target_duration))
                aligned_paths[idx] = silence_path
            finally:
                completed += 1
                if progress_callback:
                    pct = (completed / total) * 100.0
                    progress_callback(
                        pct,
                        f"ปรับความยาวเสียง… {completed}/{total} เซกเมนต์",
                    )

    tasks = [
        _align_one(idx, seg, path)
        for idx, (seg, path) in enumerate(zip(segments, tts_audio_paths))
    ]
    await asyncio.gather(*tasks)

    result_paths = [p for p in aligned_paths if p is not None]
    if len(result_paths) != total:
        raise AudioAlignmentError(
            f"Alignment produced {len(result_paths)} files, expected {total}"
        )

    if progress_callback:
        progress_callback(100.0, f"ปรับความยาวเสียงเสร็จ: {total} เซกเมนต์")

    logger.info("Audio alignment complete for %d segments", total)
    return result_paths


async def concatenate_aligned_segments(
    segments: list[Segment],
    aligned_audio_paths: list[str],
    total_duration: float,
    *,
    output_path: str | None = None,
    job_id: str | None = None,
    sample_rate: int = 24000,
    channels: int = 1,
    crossfade_ms: int | None = None,
    progress_callback: ProgressCallback = None,
) -> str:
    """
    Concatenate all aligned audio segments into a single continuous
    audio track, placing each segment at its correct timestamp and
    filling gaps with silence.

    The resulting track has the same total duration as the original
    video, with each dubbed segment placed exactly where the original
    speech was.

    Parameters
    ----------
    segments : list[Segment]
        The original transcription segments with start/end times.
    aligned_audio_paths : list[str]
        Aligned audio files in the same order as *segments*.
    total_duration : float
        Total duration of the original video in seconds.
    output_path : str, optional
        Where to save the final concatenated audio.
        Defaults to ``TEMP_DIR / job_id / dubbed_audio.wav``.
    job_id : str, optional
        Job identifier.
    sample_rate : int
        Sample rate for the output audio.
    channels : int
        Number of audio channels for the output.
    crossfade_ms : int, optional
        Crossfade duration in milliseconds between segments.
        Defaults to ``settings.CROSSFADE_MS``.
    progress_callback : callable, optional
        Progress callback.

    Returns
    -------
    str
        Path to the final concatenated audio track.

    Raises
    ------
    AudioAlignmentError
        If concatenation fails.
    """
    if len(segments) != len(aligned_audio_paths):
        raise ValueError(
            f"Mismatch: {len(segments)} segments but "
            f"{len(aligned_audio_paths)} audio files."
        )

    crossfade_ms = crossfade_ms if crossfade_ms is not None else settings.CROSSFADE_MS

    # Determine output path
    if output_path is None:
        out_dir = TEMP_DIR / (job_id or "default")
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / "dubbed_audio.wav")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if progress_callback:
        progress_callback(0.0, "กำลังรวมเสียงพากย์ทั้งหมด…")

    if not segments:
        # No segments — just generate silence for the full duration
        await generate_silence(
            output_path, total_duration, sample_rate=sample_rate, channels=channels
        )
        return output_path

    # ── Strategy: use FFmpeg complex filter to overlay segments ───────────
    # 1. Generate a silent base track of the full video duration.
    # 2. Overlay each aligned segment at its correct start time.

    temp_dir = TEMP_DIR / (job_id or "default") / "concat_temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Generate the silent base track
    base_silence_path = str(temp_dir / "base_silence.wav")
    await generate_silence(
        base_silence_path,
        total_duration,
        sample_rate=sample_rate,
        channels=channels,
    )

    if progress_callback:
        progress_callback(10.0, "สร้างแทร็กพื้นฐานเสร็จ กำลังวางเสียงแต่ละเซกเมนต์…")

    # Step 2: Build the FFmpeg complex filter graph
    # We process segments in batches if there are many (FFmpeg has
    # practical limits on filter graph complexity).
    BATCH_SIZE = 50
    current_base = base_silence_path

    total_segments = len(segments)
    processed = 0

    for batch_start in range(0, total_segments, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total_segments)
        batch_segments = segments[batch_start:batch_end]
        batch_paths = aligned_audio_paths[batch_start:batch_end]

        is_last_batch = batch_end >= total_segments
        batch_output = (
            output_path
            if is_last_batch
            else str(temp_dir / f"batch_{batch_start:04d}.wav")
        )

        await _overlay_batch(
            base_path=current_base,
            segments=batch_segments,
            audio_paths=batch_paths,
            output_path=batch_output,
            sample_rate=sample_rate,
            channels=channels,
        )

        current_base = batch_output
        processed = batch_end

        if progress_callback:
            pct = 10.0 + (processed / total_segments) * 85.0
            progress_callback(
                pct,
                f"วางเสียงเซกเมนต์… {processed}/{total_segments}",
            )

    # Verify final output
    out = Path(output_path)
    if not out.exists() or out.stat().st_size == 0:
        raise AudioAlignmentError(
            f"Concatenated audio file is missing or empty: {output_path}"
        )

    final_duration = await _get_audio_duration(output_path)
    logger.info(
        "Concatenation complete: %s (%.1fs, target was %.1fs)",
        output_path,
        final_duration,
        total_duration,
    )

    if progress_callback:
        progress_callback(100.0, "รวมเสียงพากย์เสร็จสมบูรณ์")

    return output_path


async def generate_silence(
    output_path: str,
    duration: float,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
) -> str:
    """
    Generate a silent audio file of the specified duration.

    Parameters
    ----------
    output_path : str
        Destination file path (format inferred from extension).
    duration : float
        Duration in seconds.
    sample_rate : int
        Sample rate.
    channels : int
        Number of audio channels.

    Returns
    -------
    str
        Path to the generated silence file.
    """
    if duration <= 0:
        duration = 0.01  # minimum to avoid FFmpeg errors

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    channel_layout = "mono" if channels == 1 else "stereo"

    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r={sample_rate}:cl={channel_layout}",
        "-t",
        f"{duration:.4f}",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-c:a",
        "pcm_s16le",
        output_path,
    ]

    returncode, _, stderr = await _run_subprocess(cmd)

    if returncode != 0:
        raise AudioAlignmentError(
            f"Failed to generate silence (code {returncode}): "
            f"{stderr.decode(errors='replace')[-500:]}"
        )

    return output_path


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — atempo Filter Chain Builder
# ─────────────────────────────────────────────────────────────────────────────


def _build_atempo_chain(tempo_ratio: float) -> list[str]:
    """
    Build a list of FFmpeg ``atempo`` filter expressions that together
    achieve the desired *tempo_ratio*.

    FFmpeg's ``atempo`` filter only accepts values in the range
    [0.5, 100.0] officially, but in practice values between 0.5 and
    2.0 produce the best quality.  For ratios outside this range we
    chain multiple filters.

    Parameters
    ----------
    tempo_ratio : float
        The desired tempo ratio.
        - ``> 1.0`` = speed up (audio is too long for the slot)
        - ``< 1.0`` = slow down (audio is too short for the slot)
        - ``1.0``   = no change

    Returns
    -------
    list[str]
        A list of filter expressions, e.g.
        ``["atempo=2.0", "atempo=1.5"]`` for a 3.0x speedup.

    Examples
    --------
    >>> _build_atempo_chain(1.0)
    ['atempo=1.0']

    >>> _build_atempo_chain(3.0)
    ['atempo=2.0', 'atempo=1.5']

    >>> _build_atempo_chain(0.3)
    ['atempo=0.5', 'atempo=0.6']
    """
    if tempo_ratio <= 0:
        raise AudioAlignmentError(
            f"Invalid tempo ratio: {tempo_ratio}. Must be positive."
        )

    ATEMPO_LOWER = 0.5
    ATEMPO_UPPER = 2.0

    # If within the single-filter range, use one filter
    if ATEMPO_LOWER <= tempo_ratio <= ATEMPO_UPPER:
        return [f"atempo={tempo_ratio:.4f}"]

    # Otherwise, chain filters
    filters: list[str] = []
    remaining = tempo_ratio

    if tempo_ratio > ATEMPO_UPPER:
        # Need to speed up beyond 2.0x
        while remaining > ATEMPO_UPPER:
            filters.append(f"atempo={ATEMPO_UPPER:.4f}")
            remaining /= ATEMPO_UPPER

        if remaining > 1.0 + 1e-6 or not filters:
            # Clamp the last factor to the valid range
            remaining = max(ATEMPO_LOWER, min(remaining, ATEMPO_UPPER))
            filters.append(f"atempo={remaining:.4f}")

    elif tempo_ratio < ATEMPO_LOWER:
        # Need to slow down beyond 0.5x
        while remaining < ATEMPO_LOWER:
            filters.append(f"atempo={ATEMPO_LOWER:.4f}")
            remaining /= ATEMPO_LOWER

        if remaining < 1.0 - 1e-6 or not filters:
            remaining = max(ATEMPO_LOWER, min(remaining, ATEMPO_UPPER))
            filters.append(f"atempo={remaining:.4f}")

    # Safety: ensure at least one filter
    if not filters:
        filters = [f"atempo={tempo_ratio:.4f}"]

    return filters


def compute_tempo_ratio(
    source_duration: float,
    target_duration: float,
    *,
    min_ratio: float | None = None,
    max_ratio: float | None = None,
) -> float:
    """
    Compute the tempo ratio needed to fit *source_duration* into
    *target_duration*.

    Parameters
    ----------
    source_duration : float
        Current duration of the audio (seconds).
    target_duration : float
        Desired duration (seconds).
    min_ratio : float, optional
        Minimum allowed ratio.  Defaults to ``settings.ATEMPO_MIN``.
    max_ratio : float, optional
        Maximum allowed ratio.  Defaults to ``settings.ATEMPO_MAX``.

    Returns
    -------
    float
        The clamped tempo ratio.
    """
    if target_duration <= 0 or source_duration <= 0:
        return 1.0

    min_ratio = min_ratio if min_ratio is not None else settings.ATEMPO_MIN
    max_ratio = max_ratio if max_ratio is not None else settings.ATEMPO_MAX

    ratio = source_duration / target_duration
    return _clamp(ratio, min_ratio, max_ratio)


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Overlay a Batch of Segments onto a Base Track
# ─────────────────────────────────────────────────────────────────────────────


async def _overlay_batch(
    base_path: str,
    segments: list[Segment],
    audio_paths: list[str],
    output_path: str,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
) -> str:
    """
    Overlay a batch of audio segments onto a base (silence) track
    at their correct start positions using FFmpeg's ``adelay`` and
    ``amix`` filters.

    Parameters
    ----------
    base_path : str
        Path to the base audio track (full-duration silence).
    segments : list[Segment]
        Segments with start/end times.
    audio_paths : list[str]
        Audio files to overlay, one per segment.
    output_path : str
        Where to write the result.
    sample_rate : int
        Target sample rate.
    channels : int
        Target channel count.

    Returns
    -------
    str
        Path to the output file.
    """
    n = len(segments)

    if n == 0:
        await _copy_file(base_path, output_path)
        return output_path

    # ── Build the FFmpeg complex filter graph ────────────────────────────
    # Input 0 = base silence
    # Input 1..N = segment audio files
    #
    # For each segment input, apply adelay to position it at the right
    # time, then amix all of them together with the base track.

    inputs: list[str] = ["-i", base_path]
    for path in audio_paths:
        inputs.extend(["-i", path])

    # Build filter graph
    filter_parts: list[str] = []
    mix_inputs: list[str] = ["[0:a]"]  # base track

    for i, segment in enumerate(segments):
        input_idx = i + 1
        delay_ms = int(segment.start * 1000)

        # Ensure audio is resampled to match the base track, apply delay
        filter_parts.append(
            f"[{input_idx}:a]"
            f"aresample={sample_rate},"
            f"aformat=sample_fmts=s16:channel_layouts={'mono' if channels == 1 else 'stereo'},"
            f"adelay={delay_ms}|{delay_ms}"
            f"[delayed_{i}]"
        )
        mix_inputs.append(f"[delayed_{i}]")

    # Mix all streams together
    num_inputs = len(mix_inputs)
    mix_input_str = "".join(mix_inputs)

    # Use amix to combine all audio streams
    # dropout_transition prevents volume dipping when streams end
    filter_parts.append(
        f"{mix_input_str}"
        f"amix=inputs={num_inputs}:duration=first:dropout_transition=0"
        f"[mixed]"
    )

    # Normalize volume — amix reduces volume by 1/N, so compensate
    volume_boost = min(num_inputs, 4)  # cap the boost to avoid clipping
    filter_parts.append(f"[mixed]volume={volume_boost:.1f}[out]")

    filter_graph = ";\n".join(filter_parts)

    cmd = (
        [
            settings.FFMPEG_PATH,
            *get_ffmpeg_threads_args(),
            "-y",
        ]
        + inputs
        + [
            "-filter_complex",
            filter_graph,
            "-map",
            "[out]",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-c:a",
            "pcm_s16le",
            output_path,
        ]
    )

    logger.debug(
        "Overlay batch: %d segments, filter_complex length=%d chars",
        n,
        len(filter_graph),
    )

    returncode, _, stderr = await _run_subprocess(cmd)

    if returncode != 0:
        stderr_text = stderr.decode(errors="replace")
        logger.error("FFmpeg overlay failed:\n%s", stderr_text[-2000:])
        raise AudioAlignmentError(
            f"FFmpeg overlay failed (code {returncode}):\n{stderr_text[-1500:]}"
        )

    return output_path


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Simple Concatenation (Alternative Method)
# ─────────────────────────────────────────────────────────────────────────────


async def concatenate_with_file_list(
    audio_paths: list[str],
    output_path: str,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
) -> str:
    """
    Concatenate audio files sequentially using FFmpeg's concat demuxer.

    This is a simpler alternative to the overlay approach —
    it places segments back-to-back without silence gaps.
    Useful when segments are already pre-padded with silence.

    Parameters
    ----------
    audio_paths : list[str]
        Audio files to concatenate in order.
    output_path : str
        Destination file.
    sample_rate : int
        Target sample rate.
    channels : int
        Target channels.

    Returns
    -------
    str
        Path to the concatenated audio file.
    """
    if not audio_paths:
        raise AudioAlignmentError("No audio files to concatenate.")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Create a temporary file list for FFmpeg's concat demuxer
    temp_dir = Path(output_path).parent
    list_file = temp_dir / "concat_list.txt"

    lines: list[str] = []
    for path in audio_paths:
        # FFmpeg concat list format: file '/path/to/file.wav'
        # Escape single quotes in the path
        safe_path = path.replace("'", "'\\''")
        lines.append(f"file '{safe_path}'")

    list_file.write_text("\n".join(lines), encoding="utf-8")

    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-c:a",
        "pcm_s16le",
        output_path,
    ]

    returncode, _, stderr = await _run_subprocess(cmd)

    if returncode != 0:
        raise AudioAlignmentError(
            f"FFmpeg concat failed (code {returncode}): "
            f"{stderr.decode(errors='replace')[-1000:]}"
        )

    # Cleanup the temporary list file
    try:
        list_file.unlink()
    except OSError:
        pass

    return output_path


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Pad a Segment with Silence
# ─────────────────────────────────────────────────────────────────────────────


async def pad_segment_with_silence(
    audio_path: str,
    target_duration: float,
    output_path: str,
    *,
    pad_position: str = "end",
    sample_rate: int = 24000,
    channels: int = 1,
) -> str:
    """
    Pad an audio segment with silence so it reaches *target_duration*.

    If the audio is already longer than *target_duration*, it is trimmed.

    Parameters
    ----------
    audio_path : str
        Source audio file.
    target_duration : float
        Desired output duration in seconds.
    output_path : str
        Destination file.
    pad_position : str
        Where to add silence: ``"end"`` (default), ``"start"``, or ``"both"``.
    sample_rate : int
        Sample rate.
    channels : int
        Channel count.

    Returns
    -------
    str
        Path to the padded audio file.
    """
    current_duration = await _get_audio_duration(audio_path)

    if current_duration <= 0:
        return await generate_silence(
            output_path, target_duration, sample_rate=sample_rate, channels=channels
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if current_duration >= target_duration:
        # Trim the audio to target_duration
        cmd = [
            settings.FFMPEG_PATH,
            *get_ffmpeg_threads_args(),
            "-y",
            "-i",
            audio_path,
            "-t",
            f"{target_duration:.4f}",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-c:a",
            "pcm_s16le",
            output_path,
        ]
    else:
        # Pad with silence
        pad_duration = target_duration - current_duration

        if pad_position == "end":
            filter_str = f"apad=pad_dur={pad_duration:.4f}"
        elif pad_position == "start":
            filter_str = f"adelay={int(pad_duration * 1000)}|{int(pad_duration * 1000)}"
        else:  # "both"
            half_pad = pad_duration / 2.0
            filter_str = (
                f"adelay={int(half_pad * 1000)}|{int(half_pad * 1000)},"
                f"apad=pad_dur={half_pad:.4f}"
            )

        cmd = [
            settings.FFMPEG_PATH,
            *get_ffmpeg_threads_args(),
            "-y",
            "-i",
            audio_path,
            "-af",
            filter_str,
            "-t",
            f"{target_duration:.4f}",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-c:a",
            "pcm_s16le",
            output_path,
        ]

    returncode, _, stderr = await _run_subprocess(cmd)

    if returncode != 0:
        raise AudioAlignmentError(
            f"FFmpeg pad/trim failed (code {returncode}): "
            f"{stderr.decode(errors='replace')[-500:]}"
        )

    return output_path


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Utility Helpers
# ─────────────────────────────────────────────────────────────────────────────


async def _get_audio_duration(filepath: str) -> float:
    """Get the duration of an audio file using FFprobe. Returns 0.0 on failure."""
    if not Path(filepath).exists():
        return 0.0

    cmd = [
        settings.FFPROBE_PATH,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        filepath,
    ]

    try:
        returncode, stdout, _ = await _run_subprocess(cmd, timeout=10)

        if returncode != 0:
            return 0.0

        data = json.loads(stdout.decode())
        return float(data.get("format", {}).get("duration", 0))
    except (json.JSONDecodeError, ValueError, TypeError, FileNotFoundError):
        return 0.0


async def _copy_file(src: str, dst: str) -> None:
    """Copy a file asynchronously using asyncio.to_thread."""
    import shutil

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(shutil.copy2, src, dst)


def _clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value between min_val and max_val."""
    return max(min_val, min(value, max_val))
