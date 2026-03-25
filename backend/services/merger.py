"""
Merger Service
==============

Merges dubbed audio tracks back into the original video using FFmpeg.

Key features:
    - Replace original audio with dubbed audio
    - Optionally mix original audio (lowered volume) with dubbed audio
    - Support for crossfading between segments
    - Configurable video/audio codecs and quality
    - Progress callback support for real-time UI updates
    - Subtitle embedding (optional)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

from config import OUTPUTS_DIR, TEMP_DIR, get_ffmpeg_threads_args, settings

logger = logging.getLogger(__name__)

# ── Callback type for progress reporting ─────────────────────────────────────
ProgressCallback = Optional[Callable[[float, str], None]]


async def _run_subprocess(cmd: list[str], *, timeout: int = 600) -> tuple[int, bytes, bytes]:
    """
    Run a subprocess in a thread to avoid asyncio.create_subprocess_exec
    NotImplementedError on Windows (e.g. Python 3.14).
    Returns (returncode, stdout, stderr).
    """
    def _run() -> tuple[int, bytes, bytes]:
        result = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return result.returncode, result.stdout, result.stderr

    return await asyncio.to_thread(_run)


class MergerError(Exception):
    """Raised when audio/video merging fails."""


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────


async def merge_audio_video(
    video_path: str,
    dubbed_audio_path: str,
    *,
    output_path: str | None = None,
    job_id: str | None = None,
    keep_original_audio: bool = True,
    original_audio_volume: float = 0.1,
    video_codec: str | None = None,
    audio_codec: str | None = None,
    audio_bitrate: str | None = None,
    video_crf: int | None = None,
    progress_callback: ProgressCallback = None,
) -> str:
    """
    Merge a dubbed audio track with the original video.

    Parameters
    ----------
    video_path : str
        Path to the original video file.
    dubbed_audio_path : str
        Path to the dubbed audio file (full-length, already aligned).
    output_path : str, optional
        Where to write the final video.  When *None*, a path is
        generated automatically under ``OUTPUTS_DIR / job_id``.
    job_id : str, optional
        Unique job identifier for organising output files.
    keep_original_audio : bool
        If True, the original audio is mixed in at a reduced volume
        alongside the dubbed audio.  If False, only the dubbed audio
        is used.
    original_audio_volume : float
        Volume multiplier for the original audio when mixing
        (0.0 = silent, 1.0 = full volume).  Only relevant when
        ``keep_original_audio`` is True.
    video_codec : str, optional
        FFmpeg video codec.  Defaults to ``settings.OUTPUT_VIDEO_CODEC``.
    audio_codec : str, optional
        FFmpeg audio codec.  Defaults to ``settings.OUTPUT_AUDIO_CODEC``.
    audio_bitrate : str, optional
        Audio bitrate string (e.g. "192k").
    video_crf : int, optional
        Constant Rate Factor for video quality (lower = better).
    progress_callback : callable, optional
        ``callback(percent: float, message: str)`` called during merging.

    Returns
    -------
    str
        Path to the merged output video.

    Raises
    ------
    MergerError
        If the merge operation fails.
    """
    # ── Validate inputs ──────────────────────────────────────────────────
    if not Path(video_path).exists():
        raise MergerError(f"Video file not found: {video_path}")
    if not Path(dubbed_audio_path).exists():
        raise MergerError(f"Dubbed audio file not found: {dubbed_audio_path}")

    # ── Resolve defaults ─────────────────────────────────────────────────
    video_codec = video_codec or settings.OUTPUT_VIDEO_CODEC
    audio_codec = audio_codec or settings.OUTPUT_AUDIO_CODEC
    audio_bitrate = audio_bitrate or settings.OUTPUT_AUDIO_BITRATE
    video_crf = video_crf if video_crf is not None else settings.OUTPUT_VIDEO_CRF

    # ── Determine output path ────────────────────────────────────────────
    if output_path is None:
        out_dir = OUTPUTS_DIR / (job_id or "default")
        out_dir.mkdir(parents=True, exist_ok=True)

        # Derive a filename from the original video
        original_stem = Path(video_path).stem
        safe_stem = _sanitize_stem(original_stem)
        output_path = str(out_dir / f"{safe_stem}_dubbed.mp4")
    else:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if progress_callback:
        progress_callback(0.0, "กำลังเริ่มรวมเสียงพากย์กับวิดีโอ…")

    # ── Get source duration for progress tracking ────────────────────────
    source_duration = await _get_media_duration(video_path)

    # ── Build and run the FFmpeg command ──────────────────────────────────
    if keep_original_audio and original_audio_volume > 0.0:
        cmd = _build_mix_command(
            video_path=video_path,
            dubbed_audio_path=dubbed_audio_path,
            output_path=output_path,
            original_audio_volume=original_audio_volume,
            video_codec=video_codec,
            audio_codec=audio_codec,
            audio_bitrate=audio_bitrate,
            video_crf=video_crf,
        )
    else:
        cmd = _build_replace_command(
            video_path=video_path,
            dubbed_audio_path=dubbed_audio_path,
            output_path=output_path,
            video_codec=video_codec,
            audio_codec=audio_codec,
            audio_bitrate=audio_bitrate,
            video_crf=video_crf,
        )

    logger.info("FFmpeg merge command: %s", " ".join(cmd))

    await _run_ffmpeg(
        cmd,
        source_duration=source_duration,
        progress_callback=progress_callback,
        step_label="รวมเสียง+วิดีโอ",
    )

    # ── Verify output ────────────────────────────────────────────────────
    out = Path(output_path)
    if not out.exists():
        raise MergerError(
            f"FFmpeg finished but the output file was not created: {output_path}"
        )

    if out.stat().st_size == 0:
        raise MergerError(
            f"FFmpeg finished but the output file is empty: {output_path}"
        )

    output_size_mb = round(out.stat().st_size / (1024 * 1024), 2)

    if progress_callback:
        progress_callback(100.0, f"รวมเสร็จ: {out.name} ({output_size_mb} MB)")

    logger.info(
        "Merge complete: %s (%s MB)",
        output_path,
        output_size_mb,
    )

    return output_path


async def merge_audio_segments_to_track(
    segment_audio_paths: list[str],
    segment_starts: list[float],
    segment_ends: list[float],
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
    Combine individual TTS segment audio files into a single continuous
    audio track, placing each segment at its correct time position.

    Gaps between segments are filled with silence.

    Parameters
    ----------
    segment_audio_paths : list[str]
        Ordered list of paths to individual segment audio files.
    segment_starts : list[float]
        Start times (in seconds) for each segment.
    segment_ends : list[float]
        End times (in seconds) for each segment.
    total_duration : float
        Total duration of the final audio track (usually matching
        the original video duration).
    output_path : str, optional
        Where to write the merged audio track.
    job_id : str, optional
        Job identifier for temp file organisation.
    sample_rate : int
        Output sample rate.
    channels : int
        Output channel count.
    crossfade_ms : int, optional
        Crossfade duration between adjacent segments.
    progress_callback : callable, optional
        Progress callback.

    Returns
    -------
    str
        Path to the merged audio track.

    Raises
    ------
    MergerError
        If the merge fails.
    """
    if not segment_audio_paths:
        raise MergerError("No segment audio paths provided")

    if len(segment_audio_paths) != len(segment_starts):
        raise MergerError(
            f"Mismatch: {len(segment_audio_paths)} audio files vs "
            f"{len(segment_starts)} start times"
        )

    if len(segment_audio_paths) != len(segment_ends):
        raise MergerError(
            f"Mismatch: {len(segment_audio_paths)} audio files vs "
            f"{len(segment_ends)} end times"
        )

    crossfade_ms = crossfade_ms if crossfade_ms is not None else settings.CROSSFADE_MS

    # ── Determine output path ────────────────────────────────────────────
    if output_path is None:
        out_dir = TEMP_DIR / (job_id or "default")
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / "dubbed_track.wav")
    else:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if progress_callback:
        progress_callback(0.0, "กำลังรวมเซกเมนต์เสียงเป็นแทร็กเดียว…")

    total_segments = len(segment_audio_paths)

    # ── Strategy: use FFmpeg's concat with silence padding ───────────────
    # We'll build a complex filter that:
    # 1. Generates a silence base track of total_duration
    # 2. Overlays each segment at its correct start time

    # For very many segments, build a filter graph with adelay + amix
    try:
        await _merge_with_overlay(
            segment_audio_paths=segment_audio_paths,
            segment_starts=segment_starts,
            total_duration=total_duration,
            output_path=output_path,
            sample_rate=sample_rate,
            channels=channels,
            progress_callback=progress_callback,
        )
    except MergerError:
        raise
    except Exception as exc:
        logger.warning("Overlay merge failed (%s), falling back to concat method", exc)
        # Fallback: use the simpler concat method
        await _merge_with_concat(
            segment_audio_paths=segment_audio_paths,
            segment_starts=segment_starts,
            segment_ends=segment_ends,
            total_duration=total_duration,
            output_path=output_path,
            sample_rate=sample_rate,
            channels=channels,
            job_id=job_id,
            progress_callback=progress_callback,
        )

    # ── Verify output ────────────────────────────────────────────────────
    out = Path(output_path)
    if not out.exists() or out.stat().st_size == 0:
        raise MergerError(
            f"Segment merge produced empty or missing output: {output_path}"
        )

    if progress_callback:
        progress_callback(100.0, f"รวมเซกเมนต์เสียงเสร็จ ({total_segments} เซกเมนต์)")

    logger.info(
        "Merged %d segments into %s (%.1fs)",
        total_segments,
        output_path,
        total_duration,
    )

    return output_path


async def embed_subtitles(
    video_path: str,
    subtitle_path: str,
    *,
    output_path: str | None = None,
    job_id: str | None = None,
    subtitle_codec: str = "mov_text",
    progress_callback: ProgressCallback = None,
) -> str:
    """
    Embed a subtitle track (SRT or VTT) into a video file.

    Parameters
    ----------
    video_path : str
        Input video file.
    subtitle_path : str
        Path to the subtitle file (.srt or .vtt).
    output_path : str, optional
        Where to write the output video.
    job_id : str, optional
        Job identifier.
    subtitle_codec : str
        Subtitle codec for the container (default: "mov_text" for MP4).
    progress_callback : callable, optional
        Progress callback.

    Returns
    -------
    str
        Path to the output video with embedded subtitles.
    """
    if not Path(video_path).exists():
        raise MergerError(f"Video file not found: {video_path}")
    if not Path(subtitle_path).exists():
        raise MergerError(f"Subtitle file not found: {subtitle_path}")

    if output_path is None:
        out_dir = OUTPUTS_DIR / (job_id or "default")
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(video_path).stem
        output_path = str(out_dir / f"{_sanitize_stem(stem)}_subtitled.mp4")
    else:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    source_duration = await _get_media_duration(video_path)

    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-i",
        video_path,
        "-i",
        subtitle_path,
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-c:s",
        subtitle_codec,
        "-map",
        "0:v",
        "-map",
        "0:a",
        "-map",
        "1:0",
        "-progress",
        "pipe:1",
        "-nostats",
        output_path,
    ]

    logger.info("FFmpeg subtitle embed command: %s", " ".join(cmd))

    await _run_ffmpeg(
        cmd,
        source_duration=source_duration,
        progress_callback=progress_callback,
        step_label="ฝังซับไตเติล",
    )

    out = Path(output_path)
    if not out.exists() or out.stat().st_size == 0:
        raise MergerError(f"Subtitle embedding produced empty output: {output_path}")

    logger.info("Subtitles embedded: %s", output_path)
    return output_path


async def get_output_info(output_path: str) -> dict[str, Any]:
    """
    Get metadata about a merged output video file.

    Returns
    -------
    dict
        Contains: duration, file_size_bytes, file_size_mb, width, height,
        video_codec, audio_codec.
    """
    if not Path(output_path).exists():
        raise MergerError(f"Output file not found: {output_path}")

    cmd = [
        settings.FFPROBE_PATH,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        output_path,
    ]

    returncode, stdout, stderr = await _run_subprocess(cmd, timeout=30)

    if returncode != 0:
        raise MergerError(
            f"ffprobe failed (code {returncode}): "
            f"{stderr.decode(errors='replace')[-500:]}"
        )

    try:
        data = json.loads(stdout.decode())
    except json.JSONDecodeError as exc:
        raise MergerError(f"ffprobe returned invalid JSON: {exc}") from exc

    result: dict[str, Any] = {}

    # Format-level info
    fmt = data.get("format", {})
    if "duration" in fmt:
        try:
            result["duration"] = float(fmt["duration"])
        except (ValueError, TypeError):
            pass

    file_size = Path(output_path).stat().st_size
    result["file_size_bytes"] = file_size
    result["file_size_mb"] = round(file_size / (1024 * 1024), 2)

    # Stream info
    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type", "")
        if codec_type == "video" and "width" not in result:
            result["width"] = stream.get("width")
            result["height"] = stream.get("height")
            result["video_codec"] = stream.get("codec_name")
        elif codec_type == "audio" and "audio_codec" not in result:
            result["audio_codec"] = stream.get("codec_name")

    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — FFmpeg Command Builders
# ─────────────────────────────────────────────────────────────────────────────


def _build_replace_command(
    *,
    video_path: str,
    dubbed_audio_path: str,
    output_path: str,
    video_codec: str,
    audio_codec: str,
    audio_bitrate: str,
    video_crf: int,
) -> list[str]:
    """
    Build FFmpeg command to replace the original audio entirely
    with the dubbed audio.
    """
    boost = max(0.5, min(3.0, getattr(settings, "DUBBED_AUDIO_VOLUME_BOOST", 1.0)))
    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-i",
        video_path,  # input 0: video
        "-i",
        dubbed_audio_path,  # input 1: dubbed audio
        "-map",
        "0:v:0",  # take video from input 0
        "-map",
        "1:a:0",  # take audio from input 1
        "-af",
        f"volume={boost:.2f}",  # boost dubbed audio
        "-c:v",
        video_codec,
        "-crf",
        str(video_crf),
        "-preset",
        settings.OUTPUT_VIDEO_PRESET,
        "-c:a",
        audio_codec,
        "-b:a",
        audio_bitrate,
        "-shortest",  # match the shorter stream
        "-movflags",
        "+faststart",  # web-friendly MP4
        "-progress",
        "pipe:1",
        "-nostats",
        output_path,
    ]
    return cmd


def _build_mix_command(
    *,
    video_path: str,
    dubbed_audio_path: str,
    output_path: str,
    original_audio_volume: float,
    video_codec: str,
    audio_codec: str,
    audio_bitrate: str,
    video_crf: int,
) -> list[str]:
    """
    Build FFmpeg command to mix the original audio (at reduced volume)
    with the dubbed audio.

    Uses the ``amix`` or ``amerge`` filter to combine both audio streams.
    """
    # Clamp volume
    vol = max(0.0, min(1.0, original_audio_volume))
    boost = max(0.5, min(3.0, getattr(settings, "DUBBED_AUDIO_VOLUME_BOOST", 1.0)))

    # Build filter_complex:
    #   [0:a] = original audio, lowered
    #   [1:a] = dubbed audio, boosted for prominence
    #   Mix them together
    filter_complex = (
        f"[0:a]volume={vol}[orig];"
        f"[1:a]volume={boost:.2f}[dubbed];"
        f"[orig][dubbed]amix=inputs=2:duration=shortest:dropout_transition=2[aout]"
    )

    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-i",
        video_path,  # input 0: video + original audio
        "-i",
        dubbed_audio_path,  # input 1: dubbed audio
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v:0",  # video from input 0
        "-map",
        "[aout]",  # mixed audio
        "-c:v",
        video_codec,
        "-crf",
        str(video_crf),
        "-preset",
        settings.OUTPUT_VIDEO_PRESET,
        "-c:a",
        audio_codec,
        "-b:a",
        audio_bitrate,
        "-movflags",
        "+faststart",
        "-progress",
        "pipe:1",
        "-nostats",
        output_path,
    ]
    return cmd


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Segment Merge Strategies
# ─────────────────────────────────────────────────────────────────────────────


async def _merge_with_overlay(
    *,
    segment_audio_paths: list[str],
    segment_starts: list[float],
    total_duration: float,
    output_path: str,
    sample_rate: int,
    channels: int,
    progress_callback: ProgressCallback = None,
) -> None:
    """
    Merge segments using FFmpeg's adelay filter to place each segment
    at its correct time position, then amix them all together.

    This produces the most accurate timing but can be complex for
    many segments.
    """
    n = len(segment_audio_paths)

    if n == 0:
        raise MergerError("No segments to merge")

    # For large numbers of segments, FFmpeg's filter graph can get very
    # complex. We limit this approach to ~100 segments; beyond that,
    # we fall back to the concat method.
    if n > 100:
        raise MergerError(
            f"Too many segments ({n}) for overlay method; use concat instead."
        )

    # ── Build filter_complex ─────────────────────────────────────────────
    #
    # Strategy:
    #   - Input 0: silence base track (anullsrc) of total_duration
    #   - Inputs 1..N: individual segment audio files
    #   - Apply adelay to each segment input to shift it to the correct time
    #   - amix all delayed segments + base silence together

    inputs: list[str] = []
    filter_parts: list[str] = []

    # Input 0: silence base
    channel_layout = "mono" if channels == 1 else "stereo"
    inputs += [
        "-f",
        "lavfi",
        "-t",
        f"{total_duration:.3f}",
        "-i",
        f"anullsrc=r={sample_rate}:cl={channel_layout}",
    ]

    # Inputs 1..N: segment audio files
    for path in segment_audio_paths:
        if not Path(path).exists():
            raise MergerError(f"Segment audio file not found: {path}")
        inputs += ["-i", path]

    # Build delay filters for each segment
    mix_inputs: list[str] = ["[0:a]"]  # silence base

    for idx, (path, start) in enumerate(zip(segment_audio_paths, segment_starts)):
        input_idx = idx + 1  # offset by 1 because input 0 is silence
        delay_ms = int(start * 1000)

        if delay_ms > 0:
            # adelay: delay in milliseconds, mono or stereo
            delay_str = "|".join([str(delay_ms)] * channels)
            filter_parts.append(
                f"[{input_idx}:a]adelay={delay_str}|{delay_str},"
                f"aresample={sample_rate}[d{idx}]"
            )
        else:
            filter_parts.append(f"[{input_idx}:a]aresample={sample_rate}[d{idx}]")

        mix_inputs.append(f"[d{idx}]")

    # Combine all into amix
    num_inputs = len(mix_inputs)
    mix_labels = "".join(mix_inputs)
    filter_parts.append(
        f"{mix_labels}amix=inputs={num_inputs}"
        f":duration=longest:dropout_transition=0"
        f":normalize=0[out]"
    )

    filter_complex = ";\n".join(filter_parts)

    # ── Build full command ───────────────────────────────────────────────
    cmd = (
        [
            settings.FFMPEG_PATH,
            *get_ffmpeg_threads_args(),
            "-y",
        ]
        + inputs
        + [
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-progress",
            "pipe:1",
            "-nostats",
            output_path,
        ]
    )

    logger.info(
        "Running overlay merge for %d segments (%.1fs total)",
        n,
        total_duration,
    )

    await _run_ffmpeg(
        cmd,
        source_duration=total_duration,
        progress_callback=progress_callback,
        step_label="รวมเซกเมนต์",
    )


async def _merge_with_concat(
    *,
    segment_audio_paths: list[str],
    segment_starts: list[float],
    segment_ends: list[float],
    total_duration: float,
    output_path: str,
    sample_rate: int,
    channels: int,
    job_id: str | None = None,
    progress_callback: ProgressCallback = None,
) -> None:
    """
    Merge segments by building a concat list with silence gaps.

    This approach:
    1. Creates silence files for gaps between segments
    2. Builds a concat demuxer list file
    3. Runs FFmpeg concat to produce the final track

    Less elegant than the overlay approach but works for any number
    of segments and uses less memory.
    """
    work_dir = TEMP_DIR / (job_id or "default") / "concat_merge"
    work_dir.mkdir(parents=True, exist_ok=True)

    channel_layout = "mono" if channels == 1 else "stereo"

    # ── Build ordered list of files (silence + segments) ─────────────────
    concat_entries: list[str] = []
    total_segments = len(segment_audio_paths)

    for idx in range(total_segments):
        seg_start = segment_starts[idx]
        seg_path = segment_audio_paths[idx]

        # Determine if we need a silence gap before this segment
        if idx == 0:
            gap_start = 0.0
        else:
            gap_start = segment_ends[idx - 1]

        gap_duration = seg_start - gap_start

        if gap_duration > 0.01:  # more than 10ms gap
            silence_path = str(work_dir / f"silence_{idx:04d}.wav")
            await _generate_silence_file(
                silence_path,
                duration=gap_duration,
                sample_rate=sample_rate,
                channels=channels,
            )
            concat_entries.append(silence_path)

        # Convert segment to WAV at the correct sample rate for consistency
        converted_path = str(work_dir / f"seg_{idx:04d}.wav")
        await _convert_to_wav(
            seg_path,
            converted_path,
            sample_rate=sample_rate,
            channels=channels,
        )
        concat_entries.append(converted_path)

        # Progress
        if progress_callback:
            pct = ((idx + 1) / total_segments) * 70.0  # first 70% for prep
            progress_callback(pct, f"เตรียมเซกเมนต์… {idx + 1}/{total_segments}")

    # Add trailing silence if the last segment ends before total_duration
    if segment_ends and total_duration > segment_ends[-1] + 0.01:
        trailing_silence = total_duration - segment_ends[-1]
        trailing_path = str(work_dir / "silence_trailing.wav")
        await _generate_silence_file(
            trailing_path,
            duration=trailing_silence,
            sample_rate=sample_rate,
            channels=channels,
        )
        concat_entries.append(trailing_path)

    # ── Write concat list file ───────────────────────────────────────────
    concat_list_path = str(work_dir / "concat_list.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for entry_path in concat_entries:
            # FFmpeg concat demuxer requires forward slashes and escaping
            safe_path = entry_path.replace("\\", "/").replace("'", "'\\''")
            f.write(f"file '{safe_path}'\n")

    if progress_callback:
        progress_callback(75.0, "กำลังรวมไฟล์เสียง…")

    # ── Run concat ───────────────────────────────────────────────────────
    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        concat_list_path,
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-c:a",
        "pcm_s16le",
        "-progress",
        "pipe:1",
        "-nostats",
        output_path,
    ]

    logger.info(
        "Running concat merge: %d entries (%.1fs total)",
        len(concat_entries),
        total_duration,
    )

    await _run_ffmpeg(
        cmd,
        source_duration=total_duration,
        progress_callback=progress_callback,
        step_label="รวมไฟล์เสียง",
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — FFmpeg Execution
# ─────────────────────────────────────────────────────────────────────────────


async def _run_ffmpeg(
    cmd: list[str],
    *,
    source_duration: float = 0.0,
    progress_callback: ProgressCallback = None,
    step_label: str = "FFmpeg",
) -> None:
    """
    Run an FFmpeg command in a thread to avoid asyncio subprocess
    NotImplementedError on Windows. Uses subprocess.run (no streaming progress).
    """
    if progress_callback:
        progress_callback(0.0, f"{step_label}… กำลังเริ่มต้น")

    returncode, _, stderr = await _run_subprocess(cmd, timeout=600)

    if progress_callback:
        progress_callback(100.0, f"{step_label}… เสร็จสิ้น")

    if returncode != 0:
        stderr_text = stderr.decode(errors="replace").strip()
        raise MergerError(
            f"FFmpeg exited with code {returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stderr (last 2000 chars):\n{stderr_text[-2000:]}"
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Utility Helpers
# ─────────────────────────────────────────────────────────────────────────────


async def _get_media_duration(filepath: str) -> float:
    """Get the duration of a media file using FFprobe. Returns 0.0 on failure."""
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


async def _generate_silence_file(
    output_path: str,
    duration: float,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
) -> str:
    """Generate a silent WAV file of the specified duration."""
    if duration <= 0:
        duration = 0.01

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
        raise MergerError(
            f"Failed to generate silence (code {returncode}): "
            f"{stderr.decode(errors='replace')[-500:]}"
        )

    return output_path


async def _convert_to_wav(
    input_path: str,
    output_path: str,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
) -> str:
    """Convert an audio file to WAV format at the specified sample rate."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-i",
        input_path,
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
        raise MergerError(
            f"Audio conversion failed (code {returncode}): "
            f"{stderr.decode(errors='replace')[-500:]}"
        )

    return output_path


def _parse_ffmpeg_time(time_str: str) -> Optional[float]:
    """
    Parse an FFmpeg timestamp string ``HH:MM:SS.ffffff`` into seconds.
    Returns *None* if parsing fails.
    """
    try:
        parts = time_str.strip().split(":")
        if len(parts) == 3:
            hours = float(parts[0])
            minutes = float(parts[1])
            seconds = float(parts[2])
            return hours * 3600 + minutes * 60 + seconds
        elif len(parts) == 2:
            minutes = float(parts[0])
            seconds = float(parts[1])
            return minutes * 60 + seconds
        else:
            return float(time_str)
    except (ValueError, IndexError):
        return None


def _sanitize_stem(stem: str) -> str:
    """Sanitize a filename stem for use in output paths."""
    # Remove or replace problematic characters
    for ch in '<>:"/\\|?*':
        stem = stem.replace(ch, "_")

    # Collapse multiple underscores
    while "__" in stem:
        stem = stem.replace("__", "_")

    stem = stem.strip(" ._")

    # Limit length
    if len(stem) > 80:
        stem = stem[:80]

    return stem or "output"
