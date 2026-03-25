"""
Pydantic models / schemas for the AI Video Dubbing API.

Defines all request bodies, response bodies, and internal data models
used throughout the application.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

# ─── Enums ────────────────────────────────────────────────────────────────────


class JobStatus(str, Enum):
    """Status of a dubbing job throughout its lifecycle."""

    PENDING = "pending"
    DOWNLOADING = "downloading"
    EXTRACTING_AUDIO = "extracting_audio"
    TRANSCRIBING = "transcribing"
    TRANSLATING = "translating"
    SYNTHESIZING = "synthesizing"
    ALIGNING = "aligning"
    MERGING = "merging"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class InputMode(str, Enum):
    """How the source video was provided."""

    UPLOAD = "upload"
    URL = "url"


# ─── Segment Models ──────────────────────────────────────────────────────────


class Segment(BaseModel):
    """
    A single time-aligned segment from the transcription.
    Carries both the original text and (optionally) the translated text.
    """

    id: int = Field(..., description="Segment index (0-based)")
    start: float = Field(..., ge=0, description="Start time in seconds")
    end: float = Field(..., ge=0, description="End time in seconds")
    text: str = Field(..., description="Original transcribed text")
    translated_text: Optional[str] = Field(
        None, description="Translated text for this segment"
    )
    speaker: Optional[str] = Field(
        None, description="Speaker label if diarization is available"
    )
    confidence: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Transcription confidence score"
    )

    @property
    def duration(self) -> float:
        """Duration of the segment in seconds."""
        return self.end - self.start

    @field_validator("end")
    @classmethod
    def end_must_be_after_start(cls, v: float, info) -> float:
        start = info.data.get("start")
        if start is not None and v <= start:
            raise ValueError("end must be greater than start")
        return v


class SegmentEdit(BaseModel):
    """
    Payload the user sends to correct / override a single segment's translation
    before TTS synthesis.
    """

    id: int = Field(..., description="Segment index to update")
    translated_text: str = Field(..., min_length=1, description="Corrected translation")


# ─── Transcription & Translation Results ─────────────────────────────────────


class TranscriptionResult(BaseModel):
    """Full result of the Speech-to-Text step."""

    language: str = Field(..., description="Detected source language code (ISO 639-1)")
    language_probability: Optional[float] = Field(
        None, description="Probability of the detected language"
    )
    duration: float = Field(..., ge=0, description="Total audio duration in seconds")
    segments: list[Segment] = Field(default_factory=list)
    word_count: int = Field(0, ge=0)

    @property
    def segment_count(self) -> int:
        return len(self.segments)


class TranslationResult(BaseModel):
    """Full result of the Translation step."""

    source_lang: str = Field(..., description="Source language code")
    target_lang: str = Field(..., description="Target language code")
    segments: list[Segment] = Field(default_factory=list)
    total_characters: int = Field(
        0, ge=0, description="Total translated character count"
    )


# ─── Video Info ──────────────────────────────────────────────────────────────


class VideoInfo(BaseModel):
    """Metadata about the source video file."""

    filename: str
    filepath: str
    file_size_bytes: int = Field(0, ge=0)
    duration: Optional[float] = Field(None, ge=0, description="Duration in seconds")
    width: Optional[int] = Field(None, ge=0)
    height: Optional[int] = Field(None, ge=0)
    fps: Optional[float] = Field(None, ge=0)
    codec: Optional[str] = None
    audio_codec: Optional[str] = None
    title: Optional[str] = None
    url: Optional[str] = None

    @property
    def file_size_mb(self) -> float:
        return round(self.file_size_bytes / (1024 * 1024), 2)

    @property
    def resolution(self) -> Optional[str]:
        if self.width and self.height:
            return f"{self.width}x{self.height}"
        return None


# ─── Job Models (Request / Response) ─────────────────────────────────────────


class DubbingJobCreate(BaseModel):
    """
    Payload for creating a new dubbing job.
    Either ``video_url`` or a file upload (multipart) is provided.
    """

    video_url: Optional[str] = Field(
        None, description="URL to download video from (YouTube, etc.)"
    )
    source_lang: str = Field(
        "auto", description="Source language code or 'auto' for auto-detect"
    )
    target_lang: str = Field("th", description="Target language code (default: Thai)")
    tts_voice: str = Field("th-TH-PremwadeeNeural", description="Edge TTS voice ID")
    whisper_model: str = Field("base", description="Whisper model size")
    keep_original_audio: bool = Field(
        True, description="Mix original audio (lowered) with dubbed audio"
    )
    original_audio_volume: float = Field(
        0.1,
        ge=0.0,
        le=1.0,
        description="Volume of original audio in the final mix (0.0 – 1.0)",
    )

    @field_validator("video_url")
    @classmethod
    def validate_url(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            v = v.strip()
            if not v:
                return None
            if not v.startswith(("http://", "https://")):
                raise ValueError("URL must start with http:// or https://")
        return v


class DubbingJobStatus(BaseModel):
    """Lightweight status returned when polling a running job."""

    job_id: str
    status: JobStatus
    progress: float = Field(0.0, ge=0.0, le=100.0, description="Overall progress %")
    current_step: str = Field("", description="Human-readable current step label")
    current_step_progress: float = Field(
        0.0, ge=0.0, le=100.0, description="Current step progress %"
    )
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class DubbingJobResponse(BaseModel):
    """Full job details returned after creation or on request."""

    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: JobStatus = JobStatus.PENDING
    progress: float = Field(0.0, ge=0.0, le=100.0)
    current_step: str = ""
    current_step_progress: float = 0.0
    error: Optional[str] = None

    # Input info
    input_mode: InputMode = InputMode.UPLOAD
    video_info: Optional[VideoInfo] = None

    # Pipeline config (echoed back)
    source_lang: str = "auto"
    target_lang: str = "th"
    tts_voice: str = "th-TH-PremwadeeNeural"
    whisper_model: str = "base"
    keep_original_audio: bool = True
    original_audio_volume: float = 0.1

    # Pipeline results
    transcription: Optional[TranscriptionResult] = None
    translation: Optional[TranslationResult] = None

    # Output
    output_video_path: Optional[str] = None
    output_video_url: Optional[str] = None

    # Timestamps
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    # Timing
    elapsed_seconds: Optional[float] = None
    step_timings: dict[str, float] = Field(
        default_factory=dict, description="Time (seconds) taken per pipeline step"
    )


# ─── Progress Updates (WebSocket) ────────────────────────────────────────────


class ProgressUpdate(BaseModel):
    """
    Message sent over the WebSocket connection to give the frontend
    real-time progress information.
    """

    job_id: str
    status: JobStatus
    progress: float = Field(0.0, ge=0.0, le=100.0)
    current_step: str = ""
    current_step_progress: float = 0.0
    message: str = ""
    error: Optional[str] = None
    data: Optional[dict[str, Any]] = None


# ─── Metadata / Utility Responses ────────────────────────────────────────────


class VoiceInfo(BaseModel):
    """Information about an available TTS voice."""

    voice_id: str
    name: str
    gender: str
    lang: str


class LanguageInfo(BaseModel):
    """Information about a supported language."""

    code: str
    name: str


class HealthCheckResponse(BaseModel):
    """Response from the /health endpoint."""

    status: str = "ok"
    version: str = "1.0.0"
    tools: dict[str, bool] = Field(
        default_factory=dict,
        description="Availability of external tools (ffmpeg, yt-dlp, etc.)",
    )
    whisper_model_loaded: bool = False
    uptime_seconds: Optional[float] = None


class JobListResponse(BaseModel):
    """Paginated list of dubbing jobs."""

    total: int = 0
    jobs: list[DubbingJobResponse] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Standard error body returned by the API."""

    detail: str
    error_code: Optional[str] = None
    job_id: Optional[str] = None
