"""
Video Downloader Service
========================

Downloads videos from URLs (YouTube, etc.) using yt-dlp,
or handles locally uploaded video files.

Provides metadata extraction (duration, resolution, title, etc.)
via both yt-dlp and FFprobe.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from config import TEMP_DIR, UPLOADS_DIR, settings
from models.schemas import VideoInfo

logger = logging.getLogger(__name__)

# ── Callback type for progress reporting ─────────────────────────────────────
ProgressCallback = Optional[Callable[[float, str], None]]


class VideoDownloadError(Exception):
    """Raised when a video download or probe fails."""


def _run_subprocess_sync(
    cmd: list[str],
    *,
    progress_callback: ProgressCallback = None,
) -> tuple[int, str, str]:
    """
    Run a subprocess synchronously (in a thread). Use this on Windows to avoid
    asyncio.create_subprocess_exec NotImplementedError in the event loop.
    Returns (returncode, stdout_text, stderr_text).
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
    )
    stdout_lines: list[bytes] = []
    assert proc.stdout is not None
    assert proc.stderr is not None

    while True:
        line = proc.stdout.readline()
        if not line:
            break
        stdout_lines.append(line)
        if progress_callback and b"[download]" in line and b"%" in line:
            pct = _parse_download_percent(line.decode(errors="replace"))
            if pct is not None:
                progress_callback(pct, f"กำลังดาวน์โหลด… {pct:.1f}%")

    stdout_b = b"".join(stdout_lines)
    stderr_b = proc.stderr.read()
    proc.wait()
    return proc.returncode or 0, stdout_b.decode(errors="replace"), stderr_b.decode(errors="replace")


def _run_probe_sync(cmd: list[str]) -> tuple[int, bytes, bytes]:
    """Run ffprobe (or similar) and return returncode, stdout, stderr."""
    result = subprocess.run(
        cmd,
        capture_output=True,
        timeout=60,
    )
    return result.returncode, result.stdout, result.stderr


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────


async def download_video(
    url: str,
    *,
    job_id: str | None = None,
    progress_callback: ProgressCallback = None,
) -> VideoInfo:
    """
    Download a video from *url* using yt-dlp.

    Parameters
    ----------
    url : str
        The video URL (YouTube, Vimeo, Twitter, etc.).
    job_id : str, optional
        Unique job identifier used to namespace the download directory.
    progress_callback : callable, optional
        ``callback(percent: float, message: str)`` called as the download
        progresses.

    Returns
    -------
    VideoInfo
        Metadata about the downloaded file.

    Raises
    ------
    VideoDownloadError
        If the download fails for any reason.
    """
    job_id = job_id or uuid.uuid4().hex[:12]
    download_dir = UPLOADS_DIR / job_id
    download_dir.mkdir(parents=True, exist_ok=True)

    output_template = str(download_dir / "%(title).80s.%(ext)s")

    # ── Build yt-dlp command ─────────────────────────────────────────────
    cmd: list[str] = [
        settings.YTDLP_PATH,
        "--no-playlist",
        "--merge-output-format",
        "mp4",
        "-f",
        settings.YTDLP_FORMAT,
        "--max-filesize",
        f"{settings.MAX_UPLOAD_SIZE_MB}m",
        "-o",
        output_template,
        "--print-json",  # dump JSON metadata to stdout
        "--no-simulate",  # actually download (needed with --print-json)
        "--progress",
        "--newline",  # one progress line per update
        "--no-colors",
    ]

    if settings.YTDLP_MAX_DURATION:
        cmd += ["--match-filter", f"duration<={settings.YTDLP_MAX_DURATION}"]

    if settings.YTDLP_COOKIES_FILE:
        cmd += ["--cookies", settings.YTDLP_COOKIES_FILE]

    cmd.append(url)

    logger.info("yt-dlp command: %s", " ".join(cmd))

    if progress_callback:
        progress_callback(0.0, "กำลังเริ่มดาวน์โหลดวิดีโอ…")

    # ── Run yt-dlp asynchronously ────────────────────────────────────────
    try:
        info_json = await _run_ytdlp(cmd, progress_callback)
    except Exception as exc:
        raise VideoDownloadError(f"yt-dlp failed: {exc}") from exc

    # ── Parse metadata JSON (last valid JSON line from stdout) ───────────
    metadata = _parse_ytdlp_json(info_json)

    # ── Locate the downloaded file ───────────────────────────────────────
    downloaded_file = _find_downloaded_file(download_dir, metadata)
    if downloaded_file is None:
        raise VideoDownloadError(
            "Download appeared to succeed but no video file was found "
            f"in {download_dir}"
        )

    # ── Build VideoInfo ──────────────────────────────────────────────────
    video_info = _build_video_info(downloaded_file, metadata, url)

    if progress_callback:
        progress_callback(100.0, f"ดาวน์โหลดเสร็จ: {video_info.filename}")

    logger.info(
        "Downloaded %s (%s MB, %s)",
        video_info.filename,
        video_info.file_size_mb,
        video_info.resolution or "unknown resolution",
    )

    return video_info


async def handle_uploaded_file(
    filename: str,
    content: bytes,
    *,
    job_id: str | None = None,
) -> VideoInfo:
    """
    Save an uploaded file to the uploads directory and return its metadata.

    Parameters
    ----------
    filename : str
        Original filename from the upload.
    content : bytes
        Raw file bytes.
    job_id : str, optional
        Unique job identifier.

    Returns
    -------
    VideoInfo
    """
    job_id = job_id or uuid.uuid4().hex[:12]
    upload_dir = UPLOADS_DIR / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Sanitise the filename a little
    safe_name = _sanitize_filename(filename)
    dest = upload_dir / safe_name

    # Check extension
    ext = dest.suffix.lower()
    if ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
        raise VideoDownloadError(
            f"ไม่รองรับไฟล์นามสกุล {ext!r} — "
            f"รองรับเฉพาะ: {', '.join(settings.ALLOWED_VIDEO_EXTENSIONS)}"
        )

    # Check size
    if len(content) > settings.max_upload_size_bytes:
        raise VideoDownloadError(
            f"ไฟล์ใหญ่เกินไป ({len(content) / 1024 / 1024:.1f} MB) — "
            f"สูงสุด {settings.MAX_UPLOAD_SIZE_MB} MB"
        )

    # Write to disk in a thread so we don't block the event loop
    await asyncio.to_thread(dest.write_bytes, content)

    logger.info("Saved uploaded file: %s (%d bytes)", dest, len(content))

    # Probe for metadata
    probe = await probe_video(str(dest))

    return VideoInfo(
        filename=safe_name,
        filepath=str(dest),
        file_size_bytes=len(content),
        duration=probe.get("duration"),
        width=probe.get("width"),
        height=probe.get("height"),
        fps=probe.get("fps"),
        codec=probe.get("video_codec"),
        audio_codec=probe.get("audio_codec"),
    )


async def probe_video(filepath: str) -> dict[str, Any]:
    """
    Use FFprobe to extract metadata from a local video file.

    Returns a dict with keys:
        duration, width, height, fps, video_codec, audio_codec
    """
    if not Path(filepath).exists():
        raise VideoDownloadError(f"File not found: {filepath}")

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

    try:
        # Run in thread to avoid asyncio subprocess NotImplementedError on Windows
        returncode, stdout_bytes, stderr_bytes = await asyncio.to_thread(
            _run_probe_sync, cmd
        )

        if returncode != 0:
            raise VideoDownloadError(
                f"ffprobe exited with code {returncode}: "
                f"{stderr_bytes.decode(errors='replace')}"
            )

        data = json.loads(stdout_bytes.decode())
    except json.JSONDecodeError as exc:
        raise VideoDownloadError(f"ffprobe returned invalid JSON: {exc}") from exc
    except FileNotFoundError:
        raise VideoDownloadError(
            f"ffprobe not found at '{settings.FFPROBE_PATH}'. Please install FFmpeg."
        )

    return _parse_ffprobe(data)


async def get_video_duration(filepath: str) -> float:
    """Return the duration (seconds) of a video file using FFprobe."""
    info = await probe_video(filepath)
    duration = info.get("duration")
    if duration is None:
        raise VideoDownloadError(f"Could not determine duration for {filepath}")
    return duration


def cleanup_job_files(job_id: str) -> None:
    """Remove all files associated with a job."""
    for base_dir in (UPLOADS_DIR, TEMP_DIR):
        job_dir = base_dir / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
            logger.info("Cleaned up %s", job_dir)


# ─────────────────────────────────────────────────────────────────────────────
#  Internal Helpers
# ─────────────────────────────────────────────────────────────────────────────


async def _run_ytdlp(
    cmd: list[str],
    progress_callback: ProgressCallback,
) -> str:
    """
    Execute yt-dlp in a subprocess (in a thread to avoid Windows asyncio
    subprocess NotImplementedError), stream progress to the callback,
    and return the full stdout text.
    """
    returncode, stdout_text, stderr_text = await asyncio.to_thread(
        _run_subprocess_sync,
        cmd,
        progress_callback=progress_callback,
    )

    if returncode != 0:
        raise VideoDownloadError(
            f"yt-dlp exited with code {returncode}.\nstderr: {stderr_text[-2000:]}"
        )

    return stdout_text


def _parse_download_percent(line: str) -> float | None:
    """Extract the percentage value from a yt-dlp progress line."""
    try:
        # "[download]  45.2% of ~12.34MiB ..."
        part = line.split("%")[0]  # "  [download]  45.2"
        # Walk backwards to find the number
        number_str = part.strip().split()[-1]
        return float(number_str)
    except (ValueError, IndexError):
        return None


def _parse_ytdlp_json(stdout_text: str) -> dict[str, Any]:
    """
    Extract the JSON metadata object that yt-dlp prints (with --print-json).
    It's usually the last "large" line of stdout.
    """
    # Walk lines in reverse; the JSON blob is typically the last big line.
    for line in reversed(stdout_text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {}


def _find_downloaded_file(directory: Path, metadata: dict[str, Any]) -> Path | None:
    """Locate the actual downloaded video file inside *directory*."""
    # 1. Try the filepath reported by yt-dlp JSON
    requested = metadata.get("_filename") or metadata.get("requested_downloads", [{}])[
        0
    ].get("filepath")
    if requested:
        p = Path(requested)
        if p.exists():
            return p

    # 2. Fall back to scanning the directory for video files
    video_extensions = set(settings.ALLOWED_VIDEO_EXTENSIONS) | {
        ".mp4",
        ".webm",
        ".mkv",
    }
    candidates = [
        f
        for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in video_extensions
    ]

    if not candidates:
        return None

    # Return the largest file (most likely the video, not a thumbnail etc.)
    return max(candidates, key=lambda f: f.stat().st_size)


def _build_video_info(
    filepath: Path,
    metadata: dict[str, Any],
    url: str,
) -> VideoInfo:
    """Build a VideoInfo from a file + yt-dlp metadata dict."""
    stat = filepath.stat()

    return VideoInfo(
        filename=filepath.name,
        filepath=str(filepath),
        file_size_bytes=stat.st_size,
        duration=metadata.get("duration"),
        width=metadata.get("width"),
        height=metadata.get("height"),
        fps=metadata.get("fps"),
        codec=metadata.get("vcodec"),
        audio_codec=metadata.get("acodec"),
        title=metadata.get("title"),
        url=url,
    )


def _parse_ffprobe(data: dict[str, Any]) -> dict[str, Any]:
    """Flatten ffprobe JSON into a simple dict."""
    result: dict[str, Any] = {}

    # Duration from format
    fmt = data.get("format", {})
    if "duration" in fmt:
        try:
            result["duration"] = float(fmt["duration"])
        except (ValueError, TypeError):
            pass

    # Walk streams
    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type", "")

        if codec_type == "video" and "width" not in result:
            result["width"] = stream.get("width")
            result["height"] = stream.get("height")
            result["video_codec"] = stream.get("codec_name")

            # FPS — try r_frame_rate first ("30/1" or "30000/1001")
            rfr = stream.get("r_frame_rate", "0/1")
            try:
                num, den = rfr.split("/")
                if int(den) != 0:
                    result["fps"] = round(int(num) / int(den), 3)
            except (ValueError, ZeroDivisionError):
                pass

            # Fallback duration from video stream
            if "duration" not in result and "duration" in stream:
                try:
                    result["duration"] = float(stream["duration"])
                except (ValueError, TypeError):
                    pass

        elif codec_type == "audio" and "audio_codec" not in result:
            result["audio_codec"] = stream.get("codec_name")

            # Fallback duration from audio stream
            if "duration" not in result and "duration" in stream:
                try:
                    result["duration"] = float(stream["duration"])
                except (ValueError, TypeError):
                    pass

    return result


def _sanitize_filename(filename: str) -> str:
    """Remove or replace characters that are unsafe for filenames."""
    # Keep only the basename
    name = Path(filename).name

    # Replace problematic characters
    for ch in '<>:"/\\|?*':
        name = name.replace(ch, "_")

    # Collapse multiple underscores / spaces
    while "__" in name:
        name = name.replace("__", "_")

    name = name.strip(" ._")

    # Ensure it has an extension
    if "." not in name:
        name += ".mp4"

    return name or "video.mp4"
