"""
AI Video Dubbing Online — FastAPI Application
==============================================

Main entry point for the backend server.

Endpoints
---------
- GET  /                          → Serve frontend (index.html)
- GET  /health                    → Health check + tool availability
- GET  /api/languages             → Supported languages list
- GET  /api/voices                → Available TTS voices
- GET  /api/voices/{lang}         → TTS voices for a specific language
- POST /api/jobs                  → Create a new dubbing job (upload or URL)
- GET  /api/jobs                  → List all jobs
- GET  /api/jobs/{job_id}         → Get job details
- DELETE /api/jobs/{job_id}       → Delete a job
- PUT  /api/jobs/{job_id}/segments → Edit translated segments
- POST /api/jobs/{job_id}/resume  → Re-run TTS+align+merge after edits
- GET  /api/outputs/{path}        → Serve output video files
- WS   /ws/{job_id}               → Real-time progress updates
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ── Ensure the backend package is importable ─────────────────────────────────
# When running `python main.py` from inside the backend/ directory the parent
# is not on sys.path automatically.
_backend_dir = Path(__file__).resolve().parent
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))

from config import (
    BASE_DIR,
    FRONTEND_DIR,
    OUTPUTS_DIR,
    UPLOADS_DIR,
    ensure_directories,
    settings,
    setup_logging,
    validate_external_tools,
)
from models.schemas import (
    DubbingJobCreate,
    DubbingJobResponse,
    ErrorResponse,
    HealthCheckResponse,
    InputMode,
    JobListResponse,
    JobStatus,
    LanguageInfo,
    ProgressUpdate,
    SegmentEdit,
    VoiceInfo,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  WebSocket Connection Manager
# ─────────────────────────────────────────────────────────────────────────────


class ConnectionManager:
    """Manages WebSocket connections per job_id."""

    def __init__(self) -> None:
        # job_id → set of connected WebSocket clients
        self._connections: dict[str, set[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, job_id: str) -> None:
        await websocket.accept()
        if job_id not in self._connections:
            self._connections[job_id] = set()
        self._connections[job_id].add(websocket)
        logger.info(
            "WebSocket connected: job=%s (total=%d)",
            job_id,
            len(self._connections[job_id]),
        )

    def disconnect(self, websocket: WebSocket, job_id: str) -> None:
        conns = self._connections.get(job_id)
        if conns:
            conns.discard(websocket)
            if not conns:
                del self._connections[job_id]
        logger.info("WebSocket disconnected: job=%s", job_id)

    async def broadcast(self, job_id: str, data: dict[str, Any]) -> None:
        """Send a JSON message to all WebSocket clients subscribed to *job_id*."""
        conns = self._connections.get(job_id)
        if not conns:
            return

        dead: list[WebSocket] = []
        for ws in conns:
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)

        for ws in dead:
            conns.discard(ws)
        if not conns:
            self._connections.pop(job_id, None)

    async def broadcast_progress(self, update: ProgressUpdate) -> None:
        """
        Convenience wrapper: broadcast a ProgressUpdate model to all
        clients watching the associated job.
        """
        await self.broadcast(update.job_id, update.model_dump(mode="json"))

    @property
    def active_connections(self) -> int:
        return sum(len(v) for v in self._connections.values())


ws_manager = ConnectionManager()

# ─────────────────────────────────────────────────────────────────────────────
#  Application Lifespan
# ─────────────────────────────────────────────────────────────────────────────

_start_time: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup / shutdown logic.

    On startup:
        - Configure logging
        - Ensure directories exist
        - Validate external tools (FFmpeg, yt-dlp)

    On shutdown:
        - (optional) unload Whisper model to free memory
    """
    global _start_time
    _start_time = time.time()

    setup_logging()
    ensure_directories()

    # Check external tools
    tools = validate_external_tools()
    for tool_name, available in tools.items():
        status = "✓ found" if available else "✗ NOT FOUND"
        logger.info("External tool: %-10s %s", tool_name, status)

    if not tools.get("ffmpeg"):
        logger.warning(
            "FFmpeg is not found! Most features will not work. "
            "Please install FFmpeg and make sure it's on your PATH."
        )

    # Optional: Preload Whisper model for faster first transcription
    if getattr(settings, "WHISPER_WARMUP_ON_STARTUP", False):
        try:
            from services.stt_service import get_model

            logger.info("Preloading Whisper model (%s)...", settings.WHISPER_MODEL)
            await get_model(settings.WHISPER_MODEL)
            logger.info("Whisper model ready")
        except Exception as exc:
            logger.warning("Whisper warm-up failed: %s", exc)

    logger.info(
        "AI Video Dubbing server started on http://%s:%d",
        settings.HOST,
        settings.PORT,
    )

    yield  # ── Application is running ──

    # Shutdown: unload Whisper model if loaded
    try:
        from services.stt_service import unload_model

        unload_model()
        logger.info("Whisper model unloaded on shutdown")
    except Exception:
        pass

    logger.info("Server shutting down.")


# ─────────────────────────────────────────────────────────────────────────────
#  FastAPI App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Video Dubbing Online",
    description="แปลงวิดีโอภาษาต่างประเทศเป็นวิดีโอพากย์ภาษาไทย ด้วย AI",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static Files ─────────────────────────────────────────────────────────────
# Serve the frontend directory (CSS, JS, images)
if FRONTEND_DIR.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(FRONTEND_DIR)),
        name="static",
    )

# Serve output videos so the frontend player can access them
if OUTPUTS_DIR.exists():
    app.mount(
        "/api/outputs",
        StaticFiles(directory=str(OUTPUTS_DIR)),
        name="outputs",
    )

# ─────────────────────────────────────────────────────────────────────────────
#  Frontend Route
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend():
    """Serve the main frontend page."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse(
            content=(
                "<html><body style='font-family:sans-serif;text-align:center;padding:80px'>"
                "<h1>🎬 AI Video Dubbing Online</h1>"
                "<p>Frontend files not found. Please create <code>frontend/index.html</code>.</p>"
                "<p>API docs are available at <a href='/docs'>/docs</a></p>"
                "</body></html>"
            ),
            status_code=200,
        )
    return FileResponse(str(index_path), media_type="text/html")


# ─────────────────────────────────────────────────────────────────────────────
#  Health Check
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthCheckResponse, tags=["System"])
async def health_check():
    """
    Health check endpoint.

    Returns server status, availability of external tools (FFmpeg, yt-dlp),
    and whether the Whisper model is currently loaded.
    """
    tools = validate_external_tools()

    try:
        from services.stt_service import is_model_loaded

        whisper_loaded = is_model_loaded()
    except ImportError:
        whisper_loaded = False

    uptime = time.time() - _start_time if _start_time > 0 else None

    return HealthCheckResponse(
        status="ok",
        version="1.0.0",
        tools=tools,
        whisper_model_loaded=whisper_loaded,
        uptime_seconds=round(uptime, 2) if uptime is not None else None,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Language & Voice Metadata
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/api/languages", response_model=list[LanguageInfo], tags=["Metadata"])
async def list_languages():
    """Return all supported languages for translation."""
    return [
        LanguageInfo(code=code, name=name)
        for code, name in settings.SUPPORTED_LANGUAGES.items()
    ]


@app.get("/api/voices", response_model=list[VoiceInfo], tags=["Metadata"])
async def list_all_voices():
    """Return all configured TTS voices."""
    return [
        VoiceInfo(voice_id=vid, **info) for vid, info in settings.TTS_VOICES.items()
    ]


@app.get("/api/voices/{lang_code}", response_model=list[VoiceInfo], tags=["Metadata"])
async def list_voices_for_language(lang_code: str):
    """Return TTS voices available for a specific language."""
    voices = settings.get_voices_for_lang(lang_code)
    if not voices:
        raise HTTPException(
            status_code=404,
            detail=f"No voices found for language '{lang_code}'",
        )
    return [VoiceInfo(voice_id=vid, **info) for vid, info in voices.items()]


# ─────────────────────────────────────────────────────────────────────────────
#  Job CRUD
# ─────────────────────────────────────────────────────────────────────────────


@app.post(
    "/api/jobs",
    response_model=DubbingJobResponse,
    status_code=201,
    tags=["Jobs"],
)
async def create_job(
    background_tasks: BackgroundTasks,
    video_file: UploadFile | None = File(None, description="Video file to dub"),
    video_url: str | None = Form(None, description="Video URL (YouTube, etc.)"),
    source_lang: str = Form("auto", description="Source language code or 'auto'"),
    target_lang: str = Form("th", description="Target language code"),
    tts_voice: str = Form("th-TH-PremwadeeNeural", description="TTS voice ID"),
    whisper_model: str = Form("base", description="Whisper model size"),
    keep_original_audio: bool = Form(True, description="Mix original audio"),
    original_audio_volume: float = Form(0.1, description="Original audio volume 0-1"),
):
    """
    Create a new dubbing job.

    Accepts either a **video file upload** (multipart) or a **video URL**.
    The dubbing pipeline runs asynchronously in the background.
    Connect to the WebSocket at `/ws/{job_id}` for real-time progress.
    """
    from services import pipeline
    from services.video_downloader import VideoDownloadError, handle_uploaded_file

    # Validate: must provide either a file or a URL
    has_file = video_file is not None and video_file.filename
    has_url = video_url is not None and video_url.strip()

    if not has_file and not has_url:
        raise HTTPException(
            status_code=400,
            detail="กรุณาอัปโหลดไฟล์วิดีโอ หรือระบุ URL ของวิดีโอ",
        )

    # Build the job creation params
    params = DubbingJobCreate(
        video_url=video_url if has_url else None,
        source_lang=source_lang,
        target_lang=target_lang,
        tts_voice=tts_voice,
        whisper_model=whisper_model,
        keep_original_audio=keep_original_audio,
        original_audio_volume=original_audio_volume,
    )

    # Determine input mode
    if has_file:
        input_mode = InputMode.UPLOAD

        # Read file content
        content = await video_file.read()

        # Validate size
        if len(content) > settings.max_upload_size_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"ไฟล์ใหญ่เกินไป ({len(content) / 1024 / 1024:.1f} MB). "
                    f"ขนาดสูงสุด: {settings.MAX_UPLOAD_SIZE_MB} MB"
                ),
            )

        # Validate extension
        ext = Path(video_file.filename).suffix.lower()
        if ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"ไม่รองรับไฟล์นามสกุล '{ext}'. "
                    f"รองรับ: {', '.join(settings.ALLOWED_VIDEO_EXTENSIONS)}"
                ),
            )

        # Create job first to get the job_id
        job = await pipeline.create_job(params, input_mode=input_mode)

        # Save the uploaded file
        try:
            video_info = await handle_uploaded_file(
                video_file.filename,
                content,
                job_id=job.job_id,
            )
            await pipeline.update_job(job.job_id, video_info=video_info)
        except VideoDownloadError as exc:
            await pipeline.delete_job(job.job_id)
            raise HTTPException(status_code=400, detail=str(exc))

    else:
        input_mode = InputMode.URL
        job = await pipeline.create_job(params, input_mode=input_mode)
        # Store the URL on the job object for the pipeline to use
        raw_job = await pipeline.get_job(job.job_id)
        if raw_job is not None:
            raw_job._video_url = video_url.strip()

    # Launch the pipeline in the background
    background_tasks.add_task(
        pipeline.run_pipeline,
        job.job_id,
        broadcaster=ws_manager.broadcast_progress,
    )

    # Re-fetch to get any updates from handle_uploaded_file
    job = await pipeline.get_job(job.job_id)
    return job


@app.get("/api/jobs", response_model=JobListResponse, tags=["Jobs"])
async def list_jobs():
    """List all dubbing jobs (most recent first)."""
    from services.pipeline import get_all_jobs

    jobs = await get_all_jobs()
    return JobListResponse(total=len(jobs), jobs=jobs)


@app.get("/api/jobs/{job_id}", response_model=DubbingJobResponse, tags=["Jobs"])
async def get_job(job_id: str):
    """Get detailed information about a specific dubbing job."""
    from services.pipeline import get_job as _get_job

    job = await _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบงาน: {job_id}")
    return job


@app.delete("/api/jobs/{job_id}", tags=["Jobs"])
async def delete_job(job_id: str):
    """
    Delete a job and optionally clean up its files.

    Only jobs that are completed, failed, or cancelled can be deleted.
    """
    from services.pipeline import cleanup_job
    from services.pipeline import delete_job as _delete_job
    from services.pipeline import get_job as _get_job

    job = await _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบงาน: {job_id}")

    # Don't allow deleting running jobs
    active_statuses = {
        JobStatus.PENDING,
        JobStatus.DOWNLOADING,
        JobStatus.EXTRACTING_AUDIO,
        JobStatus.TRANSCRIBING,
        JobStatus.TRANSLATING,
        JobStatus.SYNTHESIZING,
        JobStatus.ALIGNING,
        JobStatus.MERGING,
    }
    if job.status in active_statuses:
        raise HTTPException(
            status_code=409,
            detail="ไม่สามารถลบงานที่กำลังประมวลผลได้ กรุณารอจนเสร็จ",
        )

    # Clean up files
    await cleanup_job(job_id, keep_output=False)

    # Remove from store
    await _delete_job(job_id)

    return {"detail": f"ลบงาน {job_id} เรียบร้อยแล้ว"}


# ─────────────────────────────────────────────────────────────────────────────
#  Segment Editing & Pipeline Resume
# ─────────────────────────────────────────────────────────────────────────────


@app.put(
    "/api/jobs/{job_id}/segments",
    response_model=DubbingJobResponse,
    tags=["Jobs"],
)
async def edit_segments(job_id: str, edits: list[SegmentEdit]):
    """
    Edit translated segments before re-running TTS.

    Send an array of ``{id, translated_text}`` objects to update
    specific segments. Then call ``POST /api/jobs/{job_id}/resume``
    to regenerate the dubbed audio with the new translations.
    """
    from services.pipeline import get_job as _get_job
    from services.pipeline import update_segments

    job = await _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบงาน: {job_id}")

    if job.translation is None:
        raise HTTPException(
            status_code=400,
            detail="งานนี้ยังไม่มีข้อมูลการแปล — กรุณารอให้ขั้นตอนแปลภาษาเสร็จก่อน",
        )

    updated_job = await update_segments(job_id, edits)
    if updated_job is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบงาน: {job_id}")

    return updated_job


@app.post(
    "/api/jobs/{job_id}/resume",
    response_model=DubbingJobResponse,
    tags=["Jobs"],
)
async def resume_job(job_id: str, background_tasks: BackgroundTasks):
    """
    Resume the pipeline from the TTS step.

    Use this after editing translated segments (via PUT /segments).
    Re-runs TTS → align → merge to produce an updated dubbed video.
    """
    from services.pipeline import get_job as _get_job
    from services.pipeline import resume_from_tts

    job = await _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบงาน: {job_id}")

    if job.translation is None:
        raise HTTPException(
            status_code=400,
            detail="งานนี้ยังไม่มีข้อมูลการแปลให้ resume ได้",
        )

    # Reset status
    from services.pipeline import update_job as _update_job

    await _update_job(
        job_id,
        status=JobStatus.SYNTHESIZING,
        progress=0.0,
        current_step="synthesize",
        error=None,
    )

    # Launch in background
    background_tasks.add_task(
        resume_from_tts,
        job_id,
        broadcaster=ws_manager.broadcast_progress,
    )

    job = await _get_job(job_id)
    return job


# ─────────────────────────────────────────────────────────────────────────────
#  Subtitle Download
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/api/jobs/{job_id}/subtitles", tags=["Jobs"])
async def download_subtitles(
    job_id: str,
    format: str = Query("srt", description="Subtitle format: srt or vtt"),
):
    """
    Download subtitles (transcription or translation) as SRT or VTT.
    """
    from services.pipeline import get_job as _get_job
    from services.stt_service import format_segments_as_srt, format_segments_as_vtt

    job = await _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบงาน: {job_id}")

    # Prefer translated segments, fall back to transcription
    segments = None
    if job.translation and job.translation.segments:
        segments = job.translation.segments
    elif job.transcription and job.transcription.segments:
        segments = job.transcription.segments

    if not segments:
        raise HTTPException(
            status_code=400,
            detail="ยังไม่มีข้อมูลคำบรรยายสำหรับงานนี้",
        )

    if format.lower() == "vtt":
        content = format_segments_as_vtt(segments)
        media_type = "text/vtt"
        filename = f"subtitles_{job_id}.vtt"
    else:
        content = format_segments_as_srt(segments)
        media_type = "application/x-subrip"
        filename = f"subtitles_{job_id}.srt"

    return JSONResponse(
        content={"filename": filename, "content": content},
        media_type="application/json",
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Output File Access
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/api/download/{job_id}", tags=["Jobs"])
async def download_output(job_id: str):
    """
    Download the final dubbed video for a completed job.
    """
    from services.pipeline import get_job as _get_job

    job = await _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบงาน: {job_id}")

    if job.status != JobStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail="งานยังไม่เสร็จสมบูรณ์ — กรุณารอให้พากย์เสร็จก่อน",
        )

    if not job.output_video_path or not Path(job.output_video_path).exists():
        raise HTTPException(
            status_code=404,
            detail="ไม่พบไฟล์วิดีโอผลลัพธ์",
        )

    filename = Path(job.output_video_path).name
    return FileResponse(
        path=job.output_video_path,
        filename=filename,
        media_type="video/mp4",
    )


# ─────────────────────────────────────────────────────────────────────────────
#  WebSocket — Real-Time Progress
# ─────────────────────────────────────────────────────────────────────────────


@app.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    """
    WebSocket endpoint for real-time pipeline progress updates.

    The client connects to ``/ws/{job_id}`` after creating a job.
    The server pushes ProgressUpdate JSON messages as the pipeline
    progresses through each step.

    The client can also send messages:
        - ``{"type": "ping"}`` → server replies ``{"type": "pong"}``
        - ``{"type": "cancel"}`` → (future) cancel the running job
    """
    await ws_manager.connect(websocket, job_id)

    # Send the current job status immediately on connect
    try:
        from services.pipeline import get_job as _get_job

        job = await _get_job(job_id)
        if job:
            await websocket.send_json(
                {
                    "job_id": job_id,
                    "status": job.status.value,
                    "progress": job.progress,
                    "current_step": job.current_step,
                    "current_step_progress": job.current_step_progress,
                    "message": f"เชื่อมต่อสำเร็จ — สถานะปัจจุบัน: {job.status.value}",
                    "error": job.error,
                    "data": None,
                }
            )
    except Exception as exc:
        logger.warning("Failed to send initial status: %s", exc)

    try:
        while True:
            # Wait for messages from the client
            try:
                data = await asyncio.wait_for(websocket.receive_json(), timeout=30.0)
            except asyncio.TimeoutError:
                # Send a keepalive ping
                try:
                    await websocket.send_json({"type": "ping"})
                except Exception:
                    break
                continue

            msg_type = data.get("type", "")

            if msg_type == "ping":
                await websocket.send_json({"type": "pong"})

            elif msg_type == "status":
                # Client requesting current status
                job = await _get_job(job_id)
                if job:
                    await websocket.send_json(
                        {
                            "job_id": job_id,
                            "status": job.status.value,
                            "progress": job.progress,
                            "current_step": job.current_step,
                            "current_step_progress": job.current_step_progress,
                            "message": "",
                            "error": job.error,
                            "data": None,
                        }
                    )
                else:
                    await websocket.send_json(
                        {"type": "error", "detail": f"Job {job_id} not found"}
                    )

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("WebSocket error for job %s: %s", job_id, exc)
    finally:
        ws_manager.disconnect(websocket, job_id)


# ─────────────────────────────────────────────────────────────────────────────
#  Error Handlers
# ─────────────────────────────────────────────────────────────────────────────


@app.exception_handler(422)
async def validation_error_handler(request, exc):
    """Return Thai-friendly validation error messages."""
    return JSONResponse(
        status_code=422,
        content={
            "detail": "ข้อมูลที่ส่งมาไม่ถูกต้อง กรุณาตรวจสอบอีกครั้ง",
            "errors": str(exc),
        },
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Handle unexpected server errors."""
    logger.error("Internal server error: %s", exc, exc_info=True)
    import traceback

    error_detail = "เกิดข้อผิดพลาดภายในเซิร์ฟเวอร์ กรุณาลองใหม่อีกครั้ง"
    content: dict = {"detail": error_detail}
    if settings.DEBUG:
        content["error"] = str(exc)
        content["traceback"] = traceback.format_exc()
    return JSONResponse(
        status_code=500,
        content=content,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Main Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        ws_ping_interval=20,
        ws_ping_timeout=20,
        timeout_keep_alive=65,
    )
