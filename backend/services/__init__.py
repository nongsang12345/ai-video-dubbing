"""
Services package for AI Video Dubbing pipeline.

Each service handles one step of the dubbing pipeline:
    1. video_downloader  - Download video from URL (yt-dlp)
    2. audio_extractor   - Extract audio from video (FFmpeg)
    3. stt_service       - Speech-to-Text with timestamps (faster-whisper)
    4. translator        - Translate text segments (deep-translator)
    5. tts_service       - Text-to-Speech per segment (edge-tts)
    6. audio_aligner     - Align TTS duration to original (FFmpeg)
    7. merger            - Merge dubbed audio back into video (FFmpeg)
    8. pipeline          - Orchestrate the full pipeline
"""
