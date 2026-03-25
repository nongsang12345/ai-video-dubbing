"""
Configuration settings for AI Video Dubbing application.
Loads settings from environment variables and .env file.
"""

import os
import shutil
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Load .env file if it exists
load_dotenv()

# Suppress Hugging Face Hub symlinks warning on Windows (cache still works without symlinks)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOADS_DIR = BASE_DIR / "uploads"
TEMP_DIR = BASE_DIR / "temp"
OUTPUTS_DIR = BASE_DIR / "outputs"


# ── Auto-detect FFmpeg / FFprobe on Windows ──────────────────────────────────
def _find_ffmpeg_binary(name: str = "ffmpeg") -> str:
    """
    Try to locate an FFmpeg binary (ffmpeg, ffprobe, ffplay) by searching:
      1. The system PATH (via shutil.which)
      2. Common Windows install locations
    Returns the full path if found, otherwise just the bare name (so
    subprocess will raise FileNotFoundError later with a clear message).
    """
    # 1. Already on PATH?
    found = shutil.which(name)
    if found:
        return found

    # 2. Scan well-known Windows directories
    home = Path.home()
    _candidates: list[Path] = [
        # ffmpeg-downloader (pip install ffmpeg-downloader)
        home
        / "AppData"
        / "Local"
        / "ffmpegio"
        / "ffmpeg-downloader"
        / "ffmpeg"
        / "bin",
        # Chocolatey
        Path(r"C:\ProgramData\chocolatey\bin"),
        # Scoop
        home / "scoop" / "shims",
        home / "scoop" / "apps" / "ffmpeg" / "current" / "bin",
        # Winget / manual installs
        Path(r"C:\ffmpeg\bin"),
        Path(r"C:\Program Files\ffmpeg\bin"),
        Path(r"C:\Program Files (x86)\ffmpeg\bin"),
        # Project-local vendor folder
        BASE_DIR / "ffmpeg" / "bin",
        BASE_DIR / "vendor" / "ffmpeg" / "bin",
    ]

    for candidate_dir in _candidates:
        exe = candidate_dir / f"{name}.exe"
        if exe.is_file():
            # Also inject the directory into os.environ["PATH"] so that
            # child processes (yt-dlp, etc.) can find it too.
            bin_dir = str(candidate_dir)
            current_path = os.environ.get("PATH", "")
            if bin_dir not in current_path:
                os.environ["PATH"] = bin_dir + os.pathsep + current_path
            return str(exe)

    # Not found — return bare name; will fail at runtime with a clear error
    return name


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # ── Server ───────────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    CORS_ORIGINS: list[str] = ["*"]

    # ── Upload Limits ────────────────────────────────────────────────────
    MAX_UPLOAD_SIZE_MB: int = 500
    ALLOWED_VIDEO_EXTENSIONS: list[str] = [
        ".mp4",
        ".avi",
        ".mkv",
        ".mov",
        ".webm",
        ".flv",
        ".wmv",
        ".m4v",
    ]

    # ── FFmpeg ───────────────────────────────────────────────────────────
    FFMPEG_PATH: str = _find_ffmpeg_binary("ffmpeg")
    FFPROBE_PATH: str = _find_ffmpeg_binary("ffprobe")
    # 0 = use all available CPU cores for encode/decode (recommended for max speed)
    FFMPEG_THREADS: int = 0

    # ── yt-dlp ───────────────────────────────────────────────────────────
    YTDLP_PATH: str = "yt-dlp"
    YTDLP_MAX_DURATION: int = 3600  # seconds (1 hour max)
    YTDLP_FORMAT: str = "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
    YTDLP_COOKIES_FILE: Optional[str] = None  # path to cookies.txt if needed

    # ── Whisper (Speech-to-Text) ─────────────────────────────────────────
    #  Model sizes: tiny, base, small, medium, large-v2, large-v3
    #  tiny   = ~1 GB RAM, fastest, lowest accuracy
    #  base   = ~1 GB RAM, good balance
    #  small  = ~2 GB RAM, better accuracy
    #  medium = ~5 GB RAM, high accuracy
    #  large  = ~10 GB RAM, best accuracy
    WHISPER_MODEL: str = "base"
    WHISPER_DEVICE: str = "auto"  # "auto", "cpu", or "cuda"
    # On GPU: float16 = fastest; on CPU: int8 (float16 not supported)
    WHISPER_COMPUTE_TYPE: str = "int8"  # "int8", "float16", "float32"
    # Beam size: higher = more accurate but slower (5-10 recommended)
    WHISPER_BEAM_SIZE: int = 5
    WHISPER_LANGUAGE: Optional[str] = None  # None = auto-detect
    # CPU: number of threads (0 = auto). Improves transcription speed on CPU.
    WHISPER_CPU_THREADS: int = 0  # 0 = auto (use all cores)
    WHISPER_BATCH_SIZE: int = 8  # 8 = good for GPU; 4–8 for CPU. Higher = faster, more RAM
    # Use previous segment as context (improves accuracy for continuous speech)
    WHISPER_CONDITION_ON_PREVIOUS_TEXT: bool = True
    # VAD: min_silence_duration_ms (higher = fewer false cuts), speech_pad_ms (padding)
    WHISPER_VAD_MIN_SILENCE_MS: int = 300
    WHISPER_VAD_SPEECH_PAD_MS: int = 200
    # Segment merging: longer segments = better translation context
    WHISPER_MERGE_MIN_DURATION: float = 0.5  # merge if segment shorter than this
    WHISPER_MERGE_MAX_GAP: float = 0.4  # max gap (s) between segments to merge
    WHISPER_MERGE_MAX_DURATION: float = 18.0  # max merged segment duration
    # Preload Whisper on startup so first job is faster
    WHISPER_WARMUP_ON_STARTUP: bool = False  # set True to preload

    # ── Translation ──────────────────────────────────────────────────────
    DEFAULT_SOURCE_LANG: str = "auto"  # auto-detect source language
    DEFAULT_TARGET_LANG: str = "th"  # Thai
    # Run up to N segment translations in parallel (faster, more API load)
    TRANSLATION_PARALLEL_CHUNKS: int = 12
    # Batch size for Google Translate (more = fewer API calls, but may hit limits)
    TRANSLATION_BATCH_SIZE: int = 30
    # Delay between one-by-one translations when batch fails (seconds)
    TRANSLATION_RETRY_DELAY: float = 0.08

    # Supported language map: code -> display name
    SUPPORTED_LANGUAGES: dict[str, str] = {
        "th": "ไทย (Thai)",
        "en": "English",
        "zh": "中文 (Chinese)",
        "ja": "日本語 (Japanese)",
        "ko": "한국어 (Korean)",
        "vi": "Tiếng Việt (Vietnamese)",
        "es": "Español (Spanish)",
        "fr": "Français (French)",
        "de": "Deutsch (German)",
        "pt": "Português (Portuguese)",
        "ru": "Русский (Russian)",
        "ar": "العربية (Arabic)",
        "hi": "हिन्दी (Hindi)",
        "id": "Bahasa Indonesia",
        "ms": "Bahasa Melayu",
    }

    # ── TTS (Text-to-Speech) ─────────────────────────────────────────────
    DEFAULT_TTS_VOICE: str = "th-TH-PremwadeeNeural"

    # Available Thai voices
    TTS_VOICES: dict[str, dict] = {
        "th-TH-PremwadeeNeural": {
            "name": "เปรมวดี (Premwadee)",
            "gender": "Female",
            "lang": "th",
        },
        "th-TH-NiwatNeural": {
            "name": "นิวัฒน์ (Niwat)",
            "gender": "Male",
            "lang": "th",
        },
        "en-US-JennyNeural": {
            "name": "Jenny",
            "gender": "Female",
            "lang": "en",
        },
        "en-US-GuyNeural": {
            "name": "Guy",
            "gender": "Male",
            "lang": "en",
        },
        "ja-JP-NanamiNeural": {
            "name": "Nanami",
            "gender": "Female",
            "lang": "ja",
        },
        "ja-JP-KeitaNeural": {
            "name": "Keita",
            "gender": "Male",
            "lang": "ja",
        },
        "zh-CN-XiaoxiaoNeural": {
            "name": "Xiaoxiao",
            "gender": "Female",
            "lang": "zh",
        },
        "zh-CN-YunxiNeural": {
            "name": "Yunxi",
            "gender": "Male",
            "lang": "zh",
        },
        "ko-KR-SunHiNeural": {
            "name": "Sun-Hi",
            "gender": "Female",
            "lang": "ko",
        },
        "ko-KR-InJoonNeural": {
            "name": "InJoon",
            "gender": "Male",
            "lang": "ko",
        },
    }

    TTS_RATE: str = "+0%"  # speech rate adjustment
    TTS_VOLUME: str = "+15%"  # volume adjustment (+15% = เสียงพากย์ดังขึ้น)
    TTS_PITCH: str = "+0Hz"  # pitch adjustment
    # Max parallel TTS requests (higher = faster, watch for rate limits)
    TTS_MAX_CONCURRENT: int = 8

    # ── Audio Alignment ──────────────────────────────────────────────────
    ATEMPO_MIN: float = 0.5  # minimum speed factor (below = use padding)
    ATEMPO_MAX: float = 2.0  # maximum speed factor (above = use trimming)
    # Use pad/trim when tempo would exceed range (better accuracy than clamping)
    ATEMPO_USE_PAD_WHEN_UNDER: bool = True
    ATEMPO_USE_TRIM_WHEN_OVER: bool = True
    SILENCE_PADDING_MS: int = 100  # padding between segments (ms)
    CROSSFADE_MS: int = 50  # crossfade between segments (ms)
    # Max segments to align in parallel (1 = sequential, 8 = good for multi-core)
    ALIGNMENT_PARALLEL_SEGMENTS: int = 8

    # ── Output ───────────────────────────────────────────────────────────
    OUTPUT_VIDEO_CODEC: str = "libx264"
    OUTPUT_AUDIO_CODEC: str = "aac"
    OUTPUT_AUDIO_BITRATE: str = "192k"
    OUTPUT_VIDEO_CRF: int = 23  # quality: 0 (lossless) - 51 (worst)
    # x264 preset: ultrafast, superfast, veryfast, faster, fast, medium, slow, slower, veryslow
    # fast = good balance of speed vs quality
    OUTPUT_VIDEO_PRESET: str = "fast"
    KEEP_ORIGINAL_AUDIO: bool = True  # mix original audio (lowered) with dub
    ORIGINAL_AUDIO_VOLUME: float = 0.1  # 0.0 - 1.0, volume of original audio in mix
    # เสียงพากย์: คูณระดับเสียง (1.0 = ปกติ, 1.3 = ดังขึ้น 30%)
    DUBBED_AUDIO_VOLUME_BOOST: float = 1.35

    # ── Job Management ───────────────────────────────────────────────────
    MAX_CONCURRENT_JOBS: int = 3
    JOB_TIMEOUT_SECONDS: int = 3600  # 1 hour max per job
    CLEANUP_TEMP_AFTER_HOURS: int = 24  # auto-clean temp files

    # ── Logging ──────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum upload size in bytes."""
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    def get_voices_for_lang(self, lang_code: str) -> dict[str, dict]:
        """Get available TTS voices for a specific language."""
        return {
            voice_id: info
            for voice_id, info in self.TTS_VOICES.items()
            if info["lang"] == lang_code
        }


# ── Singleton instance ───────────────────────────────────────────────────
settings = Settings()


def ensure_directories() -> None:
    """Create required directories if they don't exist."""
    for directory in [UPLOADS_DIR, TEMP_DIR, OUTPUTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> None:
    """Configure logging based on settings."""
    import logging

    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format=settings.LOG_FORMAT,
    )

    # Quiet down noisy loggers
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("faster_whisper").setLevel(logging.INFO)


def get_ffmpeg_threads_args() -> list[str]:
    """Return FFmpeg -threads args for max CPU utilization. 0 = use all cores."""
    n = settings.FFMPEG_THREADS
    return ["-threads", str(n) if n > 0 else "0"]


def validate_external_tools() -> dict[str, bool]:
    """
    Check whether required external tools (FFmpeg, yt-dlp) are available.
    Returns a dict mapping tool names to availability status.
    """
    import shutil

    tools = {
        "ffmpeg": settings.FFMPEG_PATH,
        "ffprobe": settings.FFPROBE_PATH,
        "yt-dlp": settings.YTDLP_PATH,
    }

    results = {}
    for name, path in tools.items():
        resolved = shutil.which(path)
        results[name] = resolved is not None

    return results


# Run directory setup on import
ensure_directories()
