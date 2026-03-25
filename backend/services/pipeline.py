"""
Pipeline Orchestrator
=====================

Coordinates the full dubbing pipeline end-to-end:

    1. Download / accept uploaded video
    2. Extract audio from video (FFmpeg)
    3. Speech-to-Text with timestamps (faster-whisper)
    4. Translate each segment (deep-translator / Google Translate)
    5. Text-to-Speech per segment (Edge TTS)
    6. Align TTS duration to match original segments (FFmpeg atempo)
    7. Concatenate aligned segments into a single dubbed audio track
    8. Merge dubbed audio back into the original video (FFmpeg)

Each step reports progress through a callback so the frontend can
display real-time status updates via WebSocket.

Jobs are managed in-memory with a simple dict store keyed by job_id.
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from config import OUTPUTS_DIR, TEMP_DIR, UPLOADS_DIR, settings
from models.schemas import (
    DubbingJobCreate,
    DubbingJobResponse,
    InputMode,
    JobStatus,
    ProgressUpdate,
    Segment,
    SegmentEdit,
    TranscriptionResult,
    TranslationResult,
    VideoInfo,
)

logger = logging.getLogger(__name__)

# ── Type alias for the WebSocket broadcaster ─────────────────────────────────
ProgressBroadcaster = Optional[Callable[[ProgressUpdate], Any]]

# ── In-memory job store ──────────────────────────────────────────────────────
# In production you'd use Redis / a database.  For a single-server setup
# this dict works fine.
_jobs: dict[str, DubbingJobResponse] = {}
_jobs_lock = asyncio.Lock()

# Semaphore to limit concurrent pipeline executions
_pipeline_semaphore: asyncio.Semaphore | None = None


def _get_semaphore() -> asyncio.Semaphore:
    global _pipeline_semaphore
    if _pipeline_semaphore is None:
        _pipeline_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_JOBS)
    return _pipeline_semaphore


# ─────────────────────────────────────────────────────────────────────────────
#  Job Management
# ─────────────────────────────────────────────────────────────────────────────


async def create_job(
    params: DubbingJobCreate,
    *,
    input_mode: InputMode = InputMode.UPLOAD,
    video_info: VideoInfo | None = None,
) -> DubbingJobResponse:
    """
    Create a new dubbing job and store it.

    Parameters
    ----------
    params : DubbingJobCreate
        User-supplied configuration for the job.
    input_mode : InputMode
        Whether the video was uploaded or downloaded from a URL.
    video_info : VideoInfo, optional
        Pre-populated video info (for uploaded files that have already
        been saved to disk).

    Returns
    -------
    DubbingJobResponse
        The newly created job with a unique ``job_id``.
    """
    job_id = uuid.uuid4().hex[:12]

    job = DubbingJobResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        progress=0.0,
        current_step="",
        input_mode=input_mode,
        video_info=video_info,
        source_lang=params.source_lang,
        target_lang=params.target_lang,
        tts_voice=params.tts_voice,
        whisper_model=params.whisper_model,
        keep_original_audio=params.keep_original_audio,
        original_audio_volume=params.original_audio_volume,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )

    async with _jobs_lock:
        _jobs[job_id] = job

    logger.info(
        "Created job %s (mode=%s, target_lang=%s, voice=%s)",
        job_id,
        input_mode.value,
        params.target_lang,
        params.tts_voice,
    )

    return job


async def get_job(job_id: str) -> DubbingJobResponse | None:
    """Retrieve a job by its ID.  Returns None if not found."""
    async with _jobs_lock:
        return _jobs.get(job_id)


async def get_all_jobs() -> list[DubbingJobResponse]:
    """Return all jobs (most recent first)."""
    async with _jobs_lock:
        jobs = list(_jobs.values())
    jobs.sort(key=lambda j: j.created_at, reverse=True)
    return jobs


async def update_job(job_id: str, **kwargs: Any) -> DubbingJobResponse | None:
    """
    Update fields of an existing job.

    Pass keyword arguments matching ``DubbingJobResponse`` field names.
    """
    async with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return None

        for key, value in kwargs.items():
            if hasattr(job, key):
                setattr(job, key, value)

        job.updated_at = datetime.utcnow()
        return job


async def delete_job(job_id: str) -> bool:
    """Delete a job from the store. Returns True if it existed."""
    async with _jobs_lock:
        if job_id in _jobs:
            del _jobs[job_id]
            return True
        return False


async def update_segments(
    job_id: str,
    edits: list[SegmentEdit],
) -> DubbingJobResponse | None:
    """
    Apply user edits to translated segments before TTS synthesis.

    This allows the user to correct translations in the UI before
    generating the dubbed audio.
    """
    async with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return None

        if job.translation is None or not job.translation.segments:
            logger.warning("Job %s has no translated segments to edit", job_id)
            return job

        segments = job.translation.segments

        # Build a lookup by segment ID
        seg_map = {seg.id: seg for seg in segments}

        for edit in edits:
            seg = seg_map.get(edit.id)
            if seg is not None:
                seg.translated_text = edit.translated_text
                logger.debug(
                    "Job %s: updated segment %d translation → %s",
                    job_id,
                    edit.id,
                    edit.translated_text[:60],
                )

        job.updated_at = datetime.utcnow()
        return job


# ─────────────────────────────────────────────────────────────────────────────
#  Pipeline Execution
# ─────────────────────────────────────────────────────────────────────────────

# Pipeline step weights for overall progress calculation.
# These roughly represent how long each step takes relative to the others.
_STEP_WEIGHTS = {
    "download": 10.0,
    "extract_audio": 5.0,
    "transcribe": 25.0,
    "translate": 15.0,
    "synthesize": 25.0,
    "align": 10.0,
    "merge": 10.0,
}
_TOTAL_WEIGHT = sum(_STEP_WEIGHTS.values())


def _cumulative_weight_before(step_name: str) -> float:
    """Return the sum of weights for all steps before *step_name*."""
    total = 0.0
    for name, weight in _STEP_WEIGHTS.items():
        if name == step_name:
            break
        total += weight
    return total


def _step_progress_to_overall(step_name: str, step_pct: float) -> float:
    """Convert a per-step percentage (0–100) to an overall percentage."""
    # Terminal states always map to 100% or 0%
    if step_name in ("completed",):
        return 100.0
    if step_name in ("failed", "cancelled"):
        return 0.0

    before = _cumulative_weight_before(step_name)
    step_weight = _STEP_WEIGHTS.get(step_name, 10.0)
    raw = ((before + step_weight * (step_pct / 100.0)) / _TOTAL_WEIGHT) * 100.0
    return max(0.0, min(100.0, raw))


async def run_pipeline(
    job_id: str,
    *,
    broadcaster: ProgressBroadcaster = None,
) -> DubbingJobResponse:
    """
    Execute the full dubbing pipeline for the given job.

    This is the main entry point.  It should be called as a background
    task after the job has been created and (if needed) the video has
    been uploaded / URL provided.

    Parameters
    ----------
    job_id : str
        The ID of the job to process.
    broadcaster : callable, optional
        An async or sync function that accepts a ``ProgressUpdate``
        and sends it to connected WebSocket clients.

    Returns
    -------
    DubbingJobResponse
        The completed (or failed) job.
    """
    job = await get_job(job_id)
    if job is None:
        raise ValueError(f"Job not found: {job_id}")

    semaphore = _get_semaphore()

    # Wait for a slot if max concurrent jobs are running
    logger.info("Job %s waiting for pipeline slot…", job_id)
    async with semaphore:
        return await _execute_pipeline(job_id, broadcaster=broadcaster)


async def _execute_pipeline(
    job_id: str,
    *,
    broadcaster: ProgressBroadcaster = None,
) -> DubbingJobResponse:
    """Internal pipeline execution — runs inside the semaphore."""

    t0 = time.perf_counter()
    step_timings: dict[str, float] = {}

    # Helper to broadcast progress updates
    async def _broadcast(
        status: JobStatus,
        step_name: str,
        step_pct: float,
        message: str,
        *,
        error: str | None = None,
        data: dict | None = None,
    ) -> None:
        overall_pct = _step_progress_to_overall(step_name, step_pct)
        clamped_step_pct = max(0.0, min(100.0, step_pct))

        await update_job(
            job_id,
            status=status,
            progress=overall_pct,
            current_step=step_name,
            current_step_progress=clamped_step_pct,
            error=error,
        )

        if broadcaster:
            update = ProgressUpdate(
                job_id=job_id,
                status=status,
                progress=overall_pct,
                current_step=step_name,
                current_step_progress=clamped_step_pct,
                message=message,
                error=error,
                data=data,
            )
            try:
                result = broadcaster(update)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as exc:
                logger.warning("Broadcast failed: %s", exc)

    # Helper to create per-step progress callbacks
    def _make_step_callback(
        step_name: str,
        status: JobStatus,
    ) -> Callable[[float, str], None]:
        """
        Return a synchronous callback(pct, message) that schedules
        an async broadcast.
        """

        def _callback(pct: float, message: str) -> None:
            # Schedule the async broadcast on the running event loop
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(_broadcast(status, step_name, pct, message))
            except RuntimeError:
                pass  # No running loop — skip broadcast

        return _callback

    try:
        job = await get_job(job_id)
        if job is None:
            raise ValueError(f"Job {job_id} disappeared from the store")

        video_info = job.video_info
        video_path: str | None = None

        # ─── Step 1: Download video (if URL) ─────────────────────────────
        if job.input_mode == InputMode.URL and job.video_info is None:
            step_name = "download"
            step_t0 = time.perf_counter()

            await _broadcast(
                JobStatus.DOWNLOADING, step_name, 0.0, "กำลังเริ่มดาวน์โหลดวิดีโอ…"
            )

            from services.video_downloader import download_video

            # Retrieve the URL from the job — it was stored when the job
            # was created via the API endpoint.
            url = getattr(job, "_video_url", None)
            if url is None:
                # Try to find it from the job store directly
                raw_job = await get_job(job_id)
                url = getattr(raw_job, "_video_url", None)

            if not url:
                raise ValueError("Job is in URL mode but no video_url was provided.")

            video_info = await download_video(
                url,
                job_id=job_id,
                progress_callback=_make_step_callback(step_name, JobStatus.DOWNLOADING),
            )

            await update_job(job_id, video_info=video_info)
            step_timings[step_name] = time.perf_counter() - step_t0

            logger.info(
                "Step '%s' completed in %.1fs",
                step_name,
                step_timings[step_name],
            )

        if video_info is None:
            raise ValueError("No video information available for the job")

        video_path = video_info.filepath

        # ─── Step 2: Extract audio ───────────────────────────────────────
        step_name = "extract_audio"
        step_t0 = time.perf_counter()

        await _broadcast(
            JobStatus.EXTRACTING_AUDIO, step_name, 0.0, "กำลังแยกเสียงจากวิดีโอ…"
        )

        from services.audio_extractor import extract_audio

        audio_info = await extract_audio(
            video_path,
            job_id=job_id,
            output_format="wav",
            sample_rate=16000,
            channels=1,
            progress_callback=_make_step_callback(
                step_name, JobStatus.EXTRACTING_AUDIO
            ),
        )

        audio_path = audio_info.filepath
        total_duration = audio_info.duration or video_info.duration or 0.0

        step_timings[step_name] = time.perf_counter() - step_t0
        logger.info(
            "Step '%s' completed in %.1fs (audio: %.1fs)",
            step_name,
            step_timings[step_name],
            total_duration,
        )

        # ─── Step 3: Speech-to-Text ─────────────────────────────────────
        step_name = "transcribe"
        step_t0 = time.perf_counter()

        await _broadcast(
            JobStatus.TRANSCRIBING, step_name, 0.0, "กำลังถอดเสียงเป็นข้อความ…"
        )

        from services.stt_service import transcribe

        # Resolve source language
        source_lang = job.source_lang
        if source_lang in ("auto", ""):
            source_lang = None  # let Whisper auto-detect

        transcription = await transcribe(
            audio_path,
            model_size=job.whisper_model,
            language=source_lang,
            progress_callback=_make_step_callback(step_name, JobStatus.TRANSCRIBING),
        )

        await update_job(job_id, transcription=transcription)

        step_timings[step_name] = time.perf_counter() - step_t0
        logger.info(
            "Step '%s' completed in %.1fs (%d segments, lang=%s)",
            step_name,
            step_timings[step_name],
            transcription.segment_count,
            transcription.language,
        )

        if transcription.segment_count == 0:
            logger.warning("No speech segments detected in the audio")
            await _broadcast(
                JobStatus.COMPLETED,
                step_name,
                100.0,
                "ไม่พบเสียงพูดในวิดีโอ — ไม่สามารถพากย์ได้",
            )
            await update_job(
                job_id,
                status=JobStatus.COMPLETED,
                progress=100.0,
                current_step="completed",
                error="ไม่พบเสียงพูดในวิดีโอ",
            )
            return await get_job(job_id)

        segments = transcription.segments

        # ─── Step 4: Translate ───────────────────────────────────────────
        step_name = "translate"
        step_t0 = time.perf_counter()

        await _broadcast(
            JobStatus.TRANSLATING,
            step_name,
            0.0,
            f"กำลังแปลภาษา {transcription.language} → {job.target_lang}…",
        )

        from services.translator import translate_segments

        # Use the detected language as source if it was auto-detected
        detected_source = transcription.language or "auto"

        translation = await translate_segments(
            segments,
            source_lang=detected_source,
            target_lang=job.target_lang,
            progress_callback=_make_step_callback(step_name, JobStatus.TRANSLATING),
        )

        await update_job(job_id, translation=translation)
        segments = translation.segments  # segments now have translated_text

        step_timings[step_name] = time.perf_counter() - step_t0
        logger.info(
            "Step '%s' completed in %.1fs (%d chars translated)",
            step_name,
            step_timings[step_name],
            translation.total_characters,
        )

        # ─── Step 5: Text-to-Speech ─────────────────────────────────────
        step_name = "synthesize"
        step_t0 = time.perf_counter()

        await _broadcast(JobStatus.SYNTHESIZING, step_name, 0.0, "กำลังสร้างเสียงพากย์…")

        from services.tts_service import synthesize_segments

        tts_audio_paths = await synthesize_segments(
            segments,
            job_id=job_id,
            voice=job.tts_voice,
            max_concurrent=settings.TTS_MAX_CONCURRENT,
            progress_callback=_make_step_callback(step_name, JobStatus.SYNTHESIZING),
        )

        step_timings[step_name] = time.perf_counter() - step_t0
        logger.info(
            "Step '%s' completed in %.1fs (%d audio files)",
            step_name,
            step_timings[step_name],
            len(tts_audio_paths),
        )

        # ─── Step 6: Align duration ─────────────────────────────────────
        step_name = "align"
        step_t0 = time.perf_counter()

        await _broadcast(
            JobStatus.ALIGNING, step_name, 0.0, "กำลังปรับความยาวเสียงให้ตรงกับต้นฉบับ…"
        )

        from services.audio_aligner import (
            align_all_segments,
            concatenate_aligned_segments,
        )

        # Step 6a: Align individual segments
        aligned_paths = await align_all_segments(
            segments,
            tts_audio_paths,
            job_id=job_id,
            progress_callback=_make_step_callback(step_name, JobStatus.ALIGNING),
        )

        # Step 6b: Concatenate into a single track
        dubbed_audio_path = await concatenate_aligned_segments(
            segments,
            aligned_paths,
            total_duration,
            job_id=job_id,
            sample_rate=24000,
            channels=1,
        )

        step_timings[step_name] = time.perf_counter() - step_t0
        logger.info(
            "Step '%s' completed in %.1fs",
            step_name,
            step_timings[step_name],
        )

        # ─── Step 7: Merge audio + video ────────────────────────────────
        step_name = "merge"
        step_t0 = time.perf_counter()

        await _broadcast(JobStatus.MERGING, step_name, 0.0, "กำลังรวมเสียงพากย์กับวิดีโอ…")

        from services.merger import merge_audio_video

        output_video_path = await merge_audio_video(
            video_path,
            dubbed_audio_path,
            job_id=job_id,
            keep_original_audio=job.keep_original_audio,
            original_audio_volume=job.original_audio_volume,
            progress_callback=_make_step_callback(step_name, JobStatus.MERGING),
        )

        step_timings[step_name] = time.perf_counter() - step_t0
        logger.info(
            "Step '%s' completed in %.1fs",
            step_name,
            step_timings[step_name],
        )

        # ─── Done! ──────────────────────────────────────────────────────
        total_elapsed = time.perf_counter() - t0

        # Build the download URL (relative to the server root)
        output_relative = str(Path(output_video_path).relative_to(OUTPUTS_DIR)).replace(
            "\\", "/"
        )
        output_url = f"/api/outputs/{output_relative}"

        await update_job(
            job_id,
            status=JobStatus.COMPLETED,
            progress=100.0,
            current_step="completed",
            current_step_progress=100.0,
            output_video_path=output_video_path,
            output_video_url=output_url,
            elapsed_seconds=round(total_elapsed, 2),
            step_timings=step_timings,
        )

        await _broadcast(
            JobStatus.COMPLETED,
            "completed",
            100.0,
            f"พากย์เสร็จสมบูรณ์! (ใช้เวลา {total_elapsed:.1f} วินาที)",
            data={
                "output_video_url": output_url,
                "elapsed_seconds": round(total_elapsed, 2),
            },
        )

        logger.info(
            "Pipeline complete for job %s in %.1fs — %s",
            job_id,
            total_elapsed,
            output_video_path,
        )

        final_job = await get_job(job_id)
        return final_job

    except asyncio.CancelledError:
        logger.warning("Job %s was cancelled", job_id)
        await update_job(
            job_id,
            status=JobStatus.CANCELLED,
            error="Job was cancelled",
        )
        await _broadcast(
            JobStatus.CANCELLED,
            "cancelled",
            0.0,
            "งานถูกยกเลิก",
        )
        return await get_job(job_id)

    except Exception as exc:
        total_elapsed = time.perf_counter() - t0
        error_msg = str(exc)
        tb = traceback.format_exc()

        logger.error(
            "Pipeline failed for job %s after %.1fs: %s\n%s",
            job_id,
            total_elapsed,
            error_msg,
            tb,
        )

        await update_job(
            job_id,
            status=JobStatus.FAILED,
            error=error_msg,
            elapsed_seconds=round(total_elapsed, 2),
            step_timings=step_timings,
        )

        await _broadcast(
            JobStatus.FAILED,
            "failed",
            0.0,
            f"เกิดข้อผิดพลาด: {error_msg}",
            error=error_msg,
        )

        return await get_job(job_id)


# ─────────────────────────────────────────────────────────────────────────────
#  Resume Pipeline from Translation Edit
# ─────────────────────────────────────────────────────────────────────────────


async def resume_from_tts(
    job_id: str,
    *,
    broadcaster: ProgressBroadcaster = None,
) -> DubbingJobResponse:
    """
    Resume the pipeline from the TTS step onwards.

    This is used after the user has edited translated segments — we
    skip steps 1–4 and re-run steps 5–7 (TTS, align, merge).

    Parameters
    ----------
    job_id : str
        The job ID whose translations have been edited.
    broadcaster : callable, optional
        Progress broadcaster.

    Returns
    -------
    DubbingJobResponse
        The updated job.
    """
    job = await get_job(job_id)
    if job is None:
        raise ValueError(f"Job not found: {job_id}")

    if job.translation is None or not job.translation.segments:
        raise ValueError("Job has no translated segments to resume from")

    if job.video_info is None:
        raise ValueError("Job has no video information")

    semaphore = _get_semaphore()

    async with semaphore:
        return await _execute_pipeline_from_tts(job_id, broadcaster=broadcaster)


async def _execute_pipeline_from_tts(
    job_id: str,
    *,
    broadcaster: ProgressBroadcaster = None,
) -> DubbingJobResponse:
    """Resume pipeline from TTS step (steps 5–7)."""

    t0 = time.perf_counter()
    step_timings: dict[str, float] = {}

    async def _broadcast(
        status: JobStatus,
        step_name: str,
        step_pct: float,
        message: str,
        *,
        error: str | None = None,
        data: dict | None = None,
    ) -> None:
        # Terminal states
        if step_name in ("completed",):
            overall_pct = 100.0
        elif step_name in ("failed", "cancelled"):
            overall_pct = 0.0
        else:
            # For the resumed pipeline, only steps 5-7 count
            step_weights = {"synthesize": 40.0, "align": 30.0, "merge": 30.0}
            total_w = sum(step_weights.values())
            before_w = 0.0
            for name, w in step_weights.items():
                if name == step_name:
                    break
                before_w += w
            sw = step_weights.get(step_name, 30.0)
            overall_pct = ((before_w + sw * (step_pct / 100.0)) / total_w) * 100.0

        overall_pct = max(0.0, min(100.0, overall_pct))
        clamped_step_pct = max(0.0, min(100.0, step_pct))

        await update_job(
            job_id,
            status=status,
            progress=overall_pct,
            current_step=step_name,
            current_step_progress=clamped_step_pct,
            error=error,
        )

        if broadcaster:
            update = ProgressUpdate(
                job_id=job_id,
                status=status,
                progress=overall_pct,
                current_step=step_name,
                current_step_progress=clamped_step_pct,
                message=message,
                error=error,
                data=data,
            )
            try:
                result = broadcaster(update)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                pass

    def _make_step_callback(step_name: str, status: JobStatus):
        def _callback(pct: float, message: str) -> None:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(_broadcast(status, step_name, pct, message))
            except RuntimeError:
                pass

        return _callback

    try:
        job = await get_job(job_id)
        if job is None:
            raise ValueError(f"Job {job_id} not found")

        segments = job.translation.segments
        video_path = job.video_info.filepath
        total_duration = job.video_info.duration or 0.0

        if total_duration == 0.0 and job.transcription:
            total_duration = job.transcription.duration

        # ─── Step 5: TTS ─────────────────────────────────────────────────
        step_name = "synthesize"
        step_t0 = time.perf_counter()

        await _broadcast(JobStatus.SYNTHESIZING, step_name, 0.0, "กำลังสร้างเสียงพากย์ใหม่…")

        from services.tts_service import synthesize_segments

        tts_audio_paths = await synthesize_segments(
            segments,
            job_id=job_id,
            voice=job.tts_voice,
            max_concurrent=settings.TTS_MAX_CONCURRENT,
            progress_callback=_make_step_callback(step_name, JobStatus.SYNTHESIZING),
        )

        step_timings[step_name] = time.perf_counter() - step_t0

        # ─── Step 6: Align ───────────────────────────────────────────────
        step_name = "align"
        step_t0 = time.perf_counter()

        await _broadcast(JobStatus.ALIGNING, step_name, 0.0, "กำลังปรับความยาวเสียง…")

        from services.audio_aligner import (
            align_all_segments,
            concatenate_aligned_segments,
        )

        aligned_paths = await align_all_segments(
            segments,
            tts_audio_paths,
            job_id=job_id,
            progress_callback=_make_step_callback(step_name, JobStatus.ALIGNING),
        )

        dubbed_audio_path = await concatenate_aligned_segments(
            segments,
            aligned_paths,
            total_duration,
            job_id=job_id,
            sample_rate=24000,
            channels=1,
        )

        step_timings[step_name] = time.perf_counter() - step_t0

        # ─── Step 7: Merge ───────────────────────────────────────────────
        step_name = "merge"
        step_t0 = time.perf_counter()

        await _broadcast(JobStatus.MERGING, step_name, 0.0, "กำลังรวมเสียงพากย์กับวิดีโอ…")

        from services.merger import merge_audio_video

        output_video_path = await merge_audio_video(
            video_path,
            dubbed_audio_path,
            job_id=job_id,
            keep_original_audio=job.keep_original_audio,
            original_audio_volume=job.original_audio_volume,
            progress_callback=_make_step_callback(step_name, JobStatus.MERGING),
        )

        step_timings[step_name] = time.perf_counter() - step_t0

        # ─── Done ────────────────────────────────────────────────────────
        total_elapsed = time.perf_counter() - t0

        output_relative = str(Path(output_video_path).relative_to(OUTPUTS_DIR)).replace(
            "\\", "/"
        )
        output_url = f"/api/outputs/{output_relative}"

        await update_job(
            job_id,
            status=JobStatus.COMPLETED,
            progress=100.0,
            current_step="completed",
            current_step_progress=100.0,
            output_video_path=output_video_path,
            output_video_url=output_url,
            elapsed_seconds=round(total_elapsed, 2),
            step_timings=step_timings,
        )

        await _broadcast(
            JobStatus.COMPLETED,
            "completed",
            100.0,
            f"พากย์เสร็จสมบูรณ์! (ใช้เวลา {total_elapsed:.1f} วินาที)",
            data={
                "output_video_url": output_url,
                "elapsed_seconds": round(total_elapsed, 2),
            },
        )

        logger.info(
            "Resumed pipeline complete for job %s in %.1fs — %s",
            job_id,
            total_elapsed,
            output_video_path,
        )

        return await get_job(job_id)

    except asyncio.CancelledError:
        logger.warning("Job %s was cancelled", job_id)
        await update_job(
            job_id,
            status=JobStatus.CANCELLED,
            error="Job was cancelled",
        )
        return await get_job(job_id)

    except Exception as exc:
        total_elapsed = time.perf_counter() - t0
        error_msg = str(exc)

        logger.error(
            "Resumed pipeline failed for job %s after %.1fs: %s",
            job_id,
            total_elapsed,
            error_msg,
        )

        await update_job(
            job_id,
            status=JobStatus.FAILED,
            error=error_msg,
            elapsed_seconds=round(total_elapsed, 2),
            step_timings=step_timings,
        )

        await _broadcast(
            JobStatus.FAILED,
            "failed",
            0.0,
            f"เกิดข้อผิดพลาด: {error_msg}",
            error=error_msg,
        )

        return await get_job(job_id)


# ─────────────────────────────────────────────────────────────────────────────
#  Cleanup
# ─────────────────────────────────────────────────────────────────────────────


async def cleanup_job(job_id: str, *, keep_output: bool = True) -> None:
    """
    Clean up temporary files for a job.

    Parameters
    ----------
    job_id : str
        The job ID to clean up.
    keep_output : bool
        If True, keeps the final output video but removes temp files.
        If False, removes everything including the output.
    """
    import shutil

    # Remove temp files
    temp_dir = TEMP_DIR / job_id
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.info("Cleaned up temp dir: %s", temp_dir)

    # Remove uploads
    upload_dir = UPLOADS_DIR / job_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)
        logger.info("Cleaned up upload dir: %s", upload_dir)

    # Optionally remove output
    if not keep_output:
        output_dir = OUTPUTS_DIR / job_id
        if output_dir.exists():
            shutil.rmtree(output_dir, ignore_errors=True)
            logger.info("Cleaned up output dir: %s", output_dir)
