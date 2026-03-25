"""
Audio Extractor Service
=======================

Extracts audio tracks from video files using FFmpeg.

Provides functions to:
- Extract full audio from a video file (as WAV or other formats)
- Extract a specific time range of audio
- Get audio metadata (sample rate, channels, duration, codec)
- Convert audio between formats
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

from config import TEMP_DIR, get_ffmpeg_threads_args, settings

logger = logging.getLogger(__name__)

# ── Types ────────────────────────────────────────────────────────────────────
ProgressCallback = Optional[Callable[[float, str], None]]


class AudioExtractionError(Exception):
    """Raised when audio extraction or conversion fails."""


# ── Audio metadata ───────────────────────────────────────────────────────────


class AudioInfo:
    """Metadata about an audio track."""

    def __init__(
        self,
        filepath: str,
        duration: float = 0.0,
        sample_rate: int = 16000,
        channels: int = 1,
        codec: str = "unknown",
        bitrate: Optional[int] = None,
        file_size_bytes: int = 0,
    ):
        self.filepath = filepath
        self.duration = duration
        self.sample_rate = sample_rate
        self.channels = channels
        self.codec = codec
        self.bitrate = bitrate
        self.file_size_bytes = file_size_bytes

    @property
    def file_size_mb(self) -> float:
        return round(self.file_size_bytes / (1024 * 1024), 2)

    @property
    def duration_formatted(self) -> str:
        """Return duration as HH:MM:SS."""
        total = int(self.duration)
        hours, remainder = divmod(total, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def __repr__(self) -> str:
        return (
            f"AudioInfo(filepath={self.filepath!r}, duration={self.duration:.2f}s, "
            f"sample_rate={self.sample_rate}, channels={self.channels}, "
            f"codec={self.codec!r})"
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────


async def extract_audio(
    video_path: str,
    *,
    output_path: Optional[str] = None,
    job_id: Optional[str] = None,
    output_format: str = "wav",
    sample_rate: int = 16000,
    channels: int = 1,
    progress_callback: ProgressCallback = None,
) -> AudioInfo:
    """
    Extract the audio track from a video file.

    Parameters
    ----------
    video_path : str
        Path to the source video file.
    output_path : str, optional
        Where to write the extracted audio.  When *None* a path is
        generated automatically under ``TEMP_DIR / job_id``.
    job_id : str, optional
        Job identifier used to organise temp files.
    output_format : str
        Target audio format.  ``"wav"`` (default) is best for
        Whisper; ``"mp3"`` or ``"aac"`` for smaller files.
    sample_rate : int
        Target sample rate in Hz.  16 000 is the Whisper default.
    channels : int
        Number of audio channels.  1 (mono) is recommended for STT.
    progress_callback : callable, optional
        ``callback(percent, message)`` called during extraction.

    Returns
    -------
    AudioInfo
        Metadata about the extracted audio file.

    Raises
    ------
    AudioExtractionError
        If the extraction fails.
    """
    video = Path(video_path)
    if not video.exists():
        raise AudioExtractionError(f"Video file not found: {video_path}")

    # ── Determine output path ────────────────────────────────────────────
    if output_path is None:
        out_dir = TEMP_DIR / (job_id or "default")
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / f"audio.{output_format}")

    # Make sure the parent directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if progress_callback:
        progress_callback(0.0, "กำลังเริ่มแยกเสียงจากวิดีโอ…")

    # ── Get source duration for progress calculation ─────────────────────
    source_duration = await _get_duration(video_path)

    # ── Build FFmpeg command ─────────────────────────────────────────────
    cmd = _build_extract_command(
        input_path=video_path,
        output_path=output_path,
        output_format=output_format,
        sample_rate=sample_rate,
        channels=channels,
    )

    logger.info("FFmpeg extract command: %s", " ".join(cmd))

    # ── Execute ──────────────────────────────────────────────────────────
    await _run_ffmpeg(
        cmd,
        source_duration=source_duration,
        progress_callback=progress_callback,
        step_label="แยกเสียง",
    )

    # ── Verify the output exists ─────────────────────────────────────────
    out = Path(output_path)
    if not out.exists() or out.stat().st_size == 0:
        raise AudioExtractionError(
            f"FFmpeg finished but the output file is missing or empty: {output_path}"
        )

    # ── Build AudioInfo ──────────────────────────────────────────────────
    audio_info = await probe_audio(output_path)

    if progress_callback:
        progress_callback(
            100.0,
            f"แยกเสียงเสร็จ: {audio_info.duration_formatted} "
            f"({audio_info.file_size_mb} MB)",
        )

    logger.info(
        "Extracted audio: %s (%.1fs, %d Hz, %d ch, %s)",
        output_path,
        audio_info.duration,
        audio_info.sample_rate,
        audio_info.channels,
        audio_info.codec,
    )

    return audio_info


async def extract_audio_segment(
    audio_path: str,
    start: float,
    end: float,
    *,
    output_path: Optional[str] = None,
    job_id: Optional[str] = None,
    output_format: str = "wav",
    sample_rate: int = 16000,
    channels: int = 1,
) -> str:
    """
    Extract a time range from an audio file.

    Parameters
    ----------
    audio_path : str
        Source audio file.
    start : float
        Start time in seconds.
    end : float
        End time in seconds.
    output_path : str, optional
        Destination path.
    job_id : str, optional
        Job identifier for temp file organisation.
    output_format : str
        Output audio format.
    sample_rate : int
        Target sample rate.
    channels : int
        Target channel count.

    Returns
    -------
    str
        Path to the extracted audio segment.
    """
    source = Path(audio_path)
    if not source.exists():
        raise AudioExtractionError(f"Audio file not found: {audio_path}")

    if end <= start:
        raise AudioExtractionError(
            f"Invalid time range: start={start:.3f}s, end={end:.3f}s"
        )

    if output_path is None:
        out_dir = TEMP_DIR / (job_id or "default") / "segments"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / f"seg_{start:.3f}_{end:.3f}.{output_format}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    duration = end - start

    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-i",
        audio_path,
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-vn",  # no video
        output_path,
    ]

    logger.debug("Extracting segment [%.3f – %.3f] from %s", start, end, audio_path)

    returncode, _, stderr = await asyncio.to_thread(_run_cmd_sync, cmd)
    if returncode != 0:
        raise AudioExtractionError(
            f"FFmpeg segment extraction failed (code {returncode}): "
            f"{stderr.decode(errors='replace')[-1000:]}"
        )

    out = Path(output_path)
    if not out.exists() or out.stat().st_size == 0:
        raise AudioExtractionError(
            f"Segment extraction produced empty output: {output_path}"
        )

    return output_path


async def convert_audio(
    input_path: str,
    output_path: str,
    *,
    sample_rate: Optional[int] = None,
    channels: Optional[int] = None,
    bitrate: Optional[str] = None,
    progress_callback: ProgressCallback = None,
) -> AudioInfo:
    """
    Convert an audio file to a different format / encoding.

    The target format is inferred from the *output_path* extension.

    Parameters
    ----------
    input_path : str
        Source audio file.
    output_path : str
        Destination file (extension determines format).
    sample_rate : int, optional
        Target sample rate.  ``None`` keeps the original.
    channels : int, optional
        Target channel count.  ``None`` keeps the original.
    bitrate : str, optional
        Target bitrate, e.g. ``"192k"``.
    progress_callback : callable, optional
        Progress callback.

    Returns
    -------
    AudioInfo
        Metadata of the converted file.
    """
    if not Path(input_path).exists():
        raise AudioExtractionError(f"Input file not found: {input_path}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    source_duration = await _get_duration(input_path)

    cmd: list[str] = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-i",
        input_path,
        "-vn",
    ]

    if sample_rate is not None:
        cmd += ["-ar", str(sample_rate)]
    if channels is not None:
        cmd += ["-ac", str(channels)]
    if bitrate is not None:
        cmd += ["-b:a", bitrate]

    cmd.append(output_path)

    await _run_ffmpeg(
        cmd,
        source_duration=source_duration,
        progress_callback=progress_callback,
        step_label="แปลงเสียง",
    )

    return await probe_audio(output_path)


async def probe_audio(filepath: str) -> AudioInfo:
    """
    Use FFprobe to extract metadata from an audio file.

    Parameters
    ----------
    filepath : str
        Path to the audio file.

    Returns
    -------
    AudioInfo
    """
    if not Path(filepath).exists():
        raise AudioExtractionError(f"File not found: {filepath}")

    cmd = [
        settings.FFPROBE_PATH,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        filepath,
    ]

    returncode, stdout, stderr = await asyncio.to_thread(_run_cmd_sync, cmd)
    if returncode != 0:
        raise AudioExtractionError(
            f"ffprobe failed (code {returncode}): "
            f"{stderr.decode(errors='replace')[-500:]}"
        )

    try:
        data = json.loads(stdout.decode())
    except json.JSONDecodeError as exc:
        raise AudioExtractionError(f"ffprobe returned invalid JSON: {exc}") from exc

    return _parse_audio_probe(filepath, data)


async def get_audio_duration(filepath: str) -> float:
    """Return the duration in seconds of an audio file."""
    info = await probe_audio(filepath)
    return info.duration


async def generate_silence(
    output_path: str,
    duration: float,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
) -> str:
    """
    Generate a silent audio file of the given duration.

    Parameters
    ----------
    output_path : str
        Destination file path.
    duration : float
        Duration in seconds.
    sample_rate : int
        Sample rate.
    channels : int
        Number of channels.

    Returns
    -------
    str
        Path to the generated silence file.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r={sample_rate}:cl={'mono' if channels == 1 else 'stereo'}",
        "-t",
        f"{duration:.3f}",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        output_path,
    ]

    returncode, _, stderr = await asyncio.to_thread(_run_cmd_sync, cmd)
    if returncode != 0:
        raise AudioExtractionError(
            f"Failed to generate silence (code {returncode}): "
            f"{stderr.decode(errors='replace')[-500:]}"
        )

    return output_path


# ─────────────────────────────────────────────────────────────────────────────
#  Internal Helpers (sync subprocess for Windows asyncio compatibility)
# ─────────────────────────────────────────────────────────────────────────────


def _run_cmd_sync(cmd: list[str]) -> tuple[int, bytes, bytes]:
    """Run a command synchronously. Returns (returncode, stdout, stderr)."""
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    return r.returncode, r.stdout, r.stderr


def _build_extract_command(
    *,
    input_path: str,
    output_path: str,
    output_format: str,
    sample_rate: int,
    channels: int,
) -> list[str]:
    """Build the FFmpeg command list for audio extraction."""
    cmd = [
        settings.FFMPEG_PATH,
        *get_ffmpeg_threads_args(),
        "-y",  # overwrite output
        "-i",
        input_path,  # input file
        "-vn",  # no video
        "-ar",
        str(sample_rate),  # sample rate
        "-ac",
        str(channels),  # channels
    ]

    # Format-specific options
    if output_format == "wav":
        cmd += ["-c:a", "pcm_s16le"]  # 16-bit PCM for Whisper compatibility
    elif output_format == "mp3":
        cmd += ["-c:a", "libmp3lame", "-q:a", "2"]
    elif output_format in ("aac", "m4a"):
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    elif output_format == "flac":
        cmd += ["-c:a", "flac"]
    elif output_format == "ogg":
        cmd += ["-c:a", "libvorbis", "-q:a", "5"]
    # Otherwise let FFmpeg auto-select based on extension

    # Add progress output
    cmd += ["-progress", "pipe:1", "-nostats"]

    cmd.append(output_path)
    return cmd


def _run_ffmpeg_sync(
    cmd: list[str],
    *,
    source_duration: float = 0.0,
    progress_callback: ProgressCallback = None,
    step_label: str = "FFmpeg",
) -> None:
    """
    Run an FFmpeg command synchronously (for use in thread on Windows).
    Parses ``-progress pipe:1`` output to drive the progress callback.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None

    current_time_us: float = 0.0
    while True:
        line_bytes = proc.stdout.readline()
        if not line_bytes:
            break
        line = line_bytes.decode(errors="replace").strip()
        if not line:
            continue
        if line.startswith("out_time_us="):
            try:
                current_time_us = float(line.split("=", 1)[1])
            except (ValueError, IndexError):
                pass
            if progress_callback and source_duration > 0:
                elapsed_sec = current_time_us / 1_000_000.0
                pct = min((elapsed_sec / source_duration) * 100.0, 99.9)
                progress_callback(pct, f"{step_label}… {pct:.1f}%")
        elif line.startswith("out_time="):
            time_str = line.split("=", 1)[1]
            parsed = _parse_ffmpeg_time(time_str)
            if parsed is not None and progress_callback and source_duration > 0:
                pct = min((parsed / source_duration) * 100.0, 99.9)
                progress_callback(pct, f"{step_label}… {pct:.1f}%")

    stderr_data = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        stderr_text = stderr_data.decode(errors="replace").strip()
        raise AudioExtractionError(
            f"FFmpeg exited with code {proc.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stderr (last 2000 chars):\n{stderr_text[-2000:]}"
        )


async def _run_ffmpeg(
    cmd: list[str],
    *,
    source_duration: float = 0.0,
    progress_callback: ProgressCallback = None,
    step_label: str = "FFmpeg",
) -> None:
    """
    Run an FFmpeg command (in a thread on Windows to avoid asyncio subprocess
    NotImplementedError), parsing ``-progress pipe:1`` for progress.
    """
    await asyncio.to_thread(
        _run_ffmpeg_sync,
        cmd,
        source_duration=source_duration,
        progress_callback=progress_callback,
        step_label=step_label,
    )


async def _get_duration(filepath: str) -> float:
    """
    Quick helper to get the duration of a media file.
    Returns 0.0 if the duration cannot be determined (non-fatal).
    """
    try:
        info = await probe_audio(filepath)
        return info.duration
    except Exception:
        logger.warning("Could not determine duration for %s", filepath)
        return 0.0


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


def _parse_audio_probe(filepath: str, data: dict[str, Any]) -> AudioInfo:
    """Parse FFprobe JSON output into an AudioInfo object."""
    duration = 0.0
    sample_rate = 16000
    channels = 1
    codec = "unknown"
    bitrate: Optional[int] = None

    # Try format-level info first
    fmt = data.get("format", {})
    if "duration" in fmt:
        try:
            duration = float(fmt["duration"])
        except (ValueError, TypeError):
            pass
    if "bit_rate" in fmt:
        try:
            bitrate = int(fmt["bit_rate"])
        except (ValueError, TypeError):
            pass

    # Walk streams for audio-specific info
    for stream in data.get("streams", []):
        if stream.get("codec_type") != "audio":
            continue

        codec = stream.get("codec_name", codec)

        if "sample_rate" in stream:
            try:
                sample_rate = int(stream["sample_rate"])
            except (ValueError, TypeError):
                pass

        if "channels" in stream:
            try:
                channels = int(stream["channels"])
            except (ValueError, TypeError):
                pass

        # Prefer stream-level duration if format-level is missing
        if duration == 0.0 and "duration" in stream:
            try:
                duration = float(stream["duration"])
            except (ValueError, TypeError):
                pass

        if bitrate is None and "bit_rate" in stream:
            try:
                bitrate = int(stream["bit_rate"])
            except (ValueError, TypeError):
                pass

        break  # only process the first audio stream

    file_size = 0
    try:
        file_size = os.path.getsize(filepath)
    except OSError:
        pass

    return AudioInfo(
        filepath=filepath,
        duration=duration,
        sample_rate=sample_rate,
        channels=channels,
        codec=codec,
        bitrate=bitrate,
        file_size_bytes=file_size,
    )
