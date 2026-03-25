"""
Translation Service
===================

Translates text segments from one language to another using
deep-translator (Google Translate backend — free, no API key required).

Key features:
    - Translate individual strings or batches of Segment objects
    - Automatic source language detection
    - Rate-limiting / retry logic to avoid being blocked
    - Async-friendly (runs blocking translation in a thread pool)
    - Progress callback support for real-time UI updates
    - Caching of repeated translations
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import Any, Callable, Optional

from config import settings
from models.schemas import Segment, TranslationResult

logger = logging.getLogger(__name__)

# ── Callback type for progress reporting ─────────────────────────────────────
ProgressCallback = Optional[Callable[[float, str], None]]


class TranslationError(Exception):
    """Raised when translation fails."""


# ── Simple in-memory translation cache ───────────────────────────────────────
# Maps (source_lang, target_lang, text_hash) → translated_text
_translation_cache: dict[tuple[str, str, str], str] = {}
_CACHE_MAX_SIZE = 5000


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────


async def translate_segments(
    segments: list[Segment],
    *,
    source_lang: str = "auto",
    target_lang: str = "th",
    progress_callback: ProgressCallback = None,
) -> TranslationResult:
    """
    Translate all segments from *source_lang* to *target_lang*.

    Each segment's ``translated_text`` field will be populated with
    the translation.

    Parameters
    ----------
    segments : list[Segment]
        The transcribed segments to translate.  Their ``.text`` field
        is used as the source.
    source_lang : str
        Source language code (ISO 639-1) or ``"auto"`` for auto-detect.
    target_lang : str
        Target language code (ISO 639-1), e.g. ``"th"`` for Thai.
    progress_callback : callable, optional
        ``callback(percent: float, message: str)`` called as
        translation progresses.

    Returns
    -------
    TranslationResult
        Contains source/target language info and the translated segments.

    Raises
    ------
    TranslationError
        If translation fails for any segment after retries.
    """
    if not segments:
        return TranslationResult(
            source_lang=source_lang,
            target_lang=target_lang,
            segments=[],
            total_characters=0,
        )

    # Normalise language codes
    source_lang = _normalise_lang_code(source_lang)
    target_lang = _normalise_lang_code(target_lang)

    # If source and target are the same, just copy text → translated_text
    if source_lang == target_lang and source_lang != "auto":
        logger.info(
            "Source and target language are the same (%s); skipping translation.",
            source_lang,
        )
        translated_segments = _copy_segments_as_translated(segments)
        total_chars = sum(len(s.translated_text or "") for s in translated_segments)
        return TranslationResult(
            source_lang=source_lang,
            target_lang=target_lang,
            segments=translated_segments,
            total_characters=total_chars,
        )

    total = len(segments)

    if progress_callback:
        progress_callback(0.0, f"เริ่มแปลภาษา {total} เซกเมนต์…")

    logger.info(
        "Translating %d segments: %s → %s",
        total,
        source_lang,
        target_lang,
    )

    # Create the translator instance (blocking) in a thread
    translator = await asyncio.to_thread(
        _create_translator,
        source_lang,
        target_lang,
    )

    # Translate segments one by one (with batching where possible)
    translated_segments: list[Segment] = []
    total_characters = 0
    t0 = time.perf_counter()

    # Try batch translation first, fall back to one-by-one
    try:
        translated_segments, total_characters = await _translate_batch(
            translator=translator,
            segments=segments,
            source_lang=source_lang,
            target_lang=target_lang,
            progress_callback=progress_callback,
        )
    except Exception as batch_err:
        logger.warning(
            "Batch translation failed (%s), falling back to one-by-one.",
            batch_err,
        )
        translated_segments, total_characters = await _translate_one_by_one(
            translator=translator,
            segments=segments,
            source_lang=source_lang,
            target_lang=target_lang,
            progress_callback=progress_callback,
        )

    elapsed = time.perf_counter() - t0

    logger.info(
        "Translation complete: %d segments, %d characters in %.1f seconds",
        len(translated_segments),
        total_characters,
        elapsed,
    )

    if progress_callback:
        progress_callback(
            100.0,
            f"แปลเสร็จ: {len(translated_segments)} เซกเมนต์ ({total_characters:,} ตัวอักษร)",
        )

    return TranslationResult(
        source_lang=source_lang,
        target_lang=target_lang,
        segments=translated_segments,
        total_characters=total_characters,
    )


async def translate_text(
    text: str,
    *,
    source_lang: str = "auto",
    target_lang: str = "th",
) -> str:
    """
    Translate a single string.

    Parameters
    ----------
    text : str
        The text to translate.
    source_lang : str
        Source language code or ``"auto"``.
    target_lang : str
        Target language code.

    Returns
    -------
    str
        The translated text.
    """
    if not text or not text.strip():
        return text

    source_lang = _normalise_lang_code(source_lang)
    target_lang = _normalise_lang_code(target_lang)

    # Check cache
    cached = _cache_get(source_lang, target_lang, text)
    if cached is not None:
        return cached

    translator = await asyncio.to_thread(
        _create_translator,
        source_lang,
        target_lang,
    )

    result = await asyncio.to_thread(
        _translate_with_retry,
        translator,
        text,
    )

    _cache_put(source_lang, target_lang, text, result)

    return result


async def detect_language(text: str) -> str:
    """
    Detect the language of a text string using Google Translate.

    Parameters
    ----------
    text : str
        The text whose language to detect.

    Returns
    -------
    str
        ISO 639-1 language code (e.g. ``"en"``, ``"th"``, ``"ja"``).
    """
    if not text or not text.strip():
        return "und"  # undetermined

    try:
        from deep_translator import single_detection

        result = await asyncio.to_thread(single_detection, text, api_key="")
        return str(result).lower()
    except ImportError:
        logger.warning("deep_translator.single_detection not available")
        return "und"
    except Exception as exc:
        logger.warning("Language detection failed: %s", exc)
        return "und"


def get_supported_languages() -> dict[str, str]:
    """
    Return a dict of supported language codes and their names.

    Returns
    -------
    dict[str, str]
        Maps language codes to display names.
    """
    return dict(settings.SUPPORTED_LANGUAGES)


def clear_cache() -> int:
    """
    Clear the translation cache.

    Returns
    -------
    int
        Number of entries cleared.
    """
    count = len(_translation_cache)
    _translation_cache.clear()
    logger.info("Translation cache cleared (%d entries)", count)
    return count


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Translator Creation
# ─────────────────────────────────────────────────────────────────────────────


def _create_translator(
    source_lang: str,
    target_lang: str,
) -> Any:
    """
    Create a deep-translator GoogleTranslator instance (blocking).

    Parameters
    ----------
    source_lang : str
        Source language code or ``"auto"``.
    target_lang : str
        Target language code.

    Returns
    -------
    GoogleTranslator
        The translator instance.
    """
    try:
        from deep_translator import GoogleTranslator
    except ImportError as exc:
        raise TranslationError(
            "deep-translator is not installed. Run: pip install deep-translator"
        ) from exc

    try:
        translator = GoogleTranslator(
            source=source_lang,
            target=target_lang,
        )
        return translator
    except Exception as exc:
        raise TranslationError(
            f"Failed to create translator ({source_lang} → {target_lang}): {exc}"
        ) from exc


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Batch Translation
# ─────────────────────────────────────────────────────────────────────────────


async def _translate_single_batch(
    *,
    translator: Any,
    batch: list[Segment],
    source_lang: str,
    target_lang: str,
) -> list[Segment]:
    """Translate one batch of segments. Used for parallel batch translation."""
    texts = [seg.text for seg in batch]
    results: list[str | None] = []
    texts_to_translate: list[str] = []
    text_indices: list[int] = []

    for i, text in enumerate(texts):
        cached = _cache_get(source_lang, target_lang, text)
        if cached is not None:
            results.append(cached)
        else:
            results.append(None)
            texts_to_translate.append(text)
            text_indices.append(i)

    if texts_to_translate:
        new_translations = await asyncio.to_thread(
            _translate_batch_sync,
            translator,
            texts_to_translate,
        )
        for idx, (orig_text, translated) in enumerate(
            zip(texts_to_translate, new_translations)
        ):
            result_idx = text_indices[idx]
            results[result_idx] = translated
            _cache_put(source_lang, target_lang, orig_text, translated)

    out: list[Segment] = []
    for seg, translated_text in zip(batch, results):
        translated_text = translated_text or seg.text
        new_seg = seg.model_copy()
        new_seg.translated_text = translated_text
        out.append(new_seg)
    return out


async def _translate_batch(
    *,
    translator: Any,
    segments: list[Segment],
    source_lang: str,
    target_lang: str,
    progress_callback: ProgressCallback = None,
) -> tuple[list[Segment], int]:
    """
    Translate segments in small batches. Runs up to TRANSLATION_PARALLEL_CHUNKS
    batches in parallel for speed.

    Returns
    -------
    tuple[list[Segment], int]
        (translated_segments, total_character_count)
    """
    BATCH_SIZE = max(10, getattr(settings, "TRANSLATION_BATCH_SIZE", 25))
    total = len(segments)
    max_parallel = max(1, getattr(settings, "TRANSLATION_PARALLEL_CHUNKS", 8))

    # Build list of batches (start, end)
    batch_ranges = []
    for batch_start in range(0, total, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total)
        batch_ranges.append((batch_start, batch_end))

    translated_order: list[tuple[int, list[Segment]]] = []
    semaphore = asyncio.Semaphore(max_parallel)

    async def do_one_batch(batch_start: int, batch_end: int) -> tuple[int, list[Segment]]:
        async with semaphore:
            batch = segments[batch_start:batch_end]
            result = await _translate_single_batch(
                translator=translator,
                batch=batch,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            if progress_callback:
                pct = (batch_end / total) * 100.0
                progress_callback(
                    pct,
                    f"แปลภาษา… {batch_end}/{total} เซกเมนต์",
                )
            return (batch_start, result)

    tasks = [do_one_batch(start, end) for start, end in batch_ranges]
    results_list = await asyncio.gather(*tasks, return_exceptions=True)

    for r in results_list:
        if isinstance(r, Exception):
            raise TranslationError(f"Batch translation failed: {r}") from r
        translated_order.append(r)

    translated_order.sort(key=lambda x: x[0])
    translated_segments = []
    for _, batch_segments in translated_order:
        translated_segments.extend(batch_segments)
    total_characters = sum(
        len(s.translated_text or "") for s in translated_segments
    )
    return translated_segments, total_characters


def _translate_batch_sync(
    translator: Any,
    texts: list[str],
) -> list[str]:
    """
    Translate a list of texts using the translator's batch method.
    This runs synchronously inside a thread.
    """
    try:
        results = translator.translate_batch(texts)
        return [r if r else t for r, t in zip(results, texts)]
    except AttributeError:
        # translate_batch not available, translate one by one
        return [_translate_with_retry(translator, t) for t in texts]
    except Exception:
        # Fall back to one-by-one
        return [_translate_with_retry(translator, t) for t in texts]


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — One-by-One Translation (Fallback)
# ─────────────────────────────────────────────────────────────────────────────


async def _translate_one_by_one(
    *,
    translator: Any,
    segments: list[Segment],
    source_lang: str,
    target_lang: str,
    progress_callback: ProgressCallback = None,
) -> tuple[list[Segment], int]:
    """
    Translate each segment individually with retry logic.
    This is the safe fallback when batch translation fails.

    Returns
    -------
    tuple[list[Segment], int]
        (translated_segments, total_character_count)
    """
    total = len(segments)
    translated_segments: list[Segment] = []
    total_characters = 0
    failed_count = 0

    for i, seg in enumerate(segments):
        text = seg.text.strip()

        if not text:
            new_seg = seg.model_copy()
            new_seg.translated_text = ""
            translated_segments.append(new_seg)
            continue

        # Check cache
        cached = _cache_get(source_lang, target_lang, text)
        if cached is not None:
            new_seg = seg.model_copy()
            new_seg.translated_text = cached
            translated_segments.append(new_seg)
            total_characters += len(cached)
        else:
            try:
                translated_text = await asyncio.to_thread(
                    _translate_with_retry,
                    translator,
                    text,
                )
                _cache_put(source_lang, target_lang, text, translated_text)

                new_seg = seg.model_copy()
                new_seg.translated_text = translated_text
                translated_segments.append(new_seg)
                total_characters += len(translated_text)

            except Exception as exc:
                logger.warning(
                    "Failed to translate segment %d (%s): %s",
                    seg.id,
                    text[:50],
                    exc,
                )
                failed_count += 1
                # Use original text as fallback
                new_seg = seg.model_copy()
                new_seg.translated_text = text
                translated_segments.append(new_seg)
                total_characters += len(text)

        # Report progress
        if progress_callback:
            done = i + 1
            pct = (done / total) * 100.0
            progress_callback(
                pct,
                f"แปลภาษา… {done}/{total} เซกเมนต์",
            )

        # Small delay to avoid hitting rate limits
        retry_delay = getattr(settings, "TRANSLATION_RETRY_DELAY", 0.15)
        if i < total - 1 and retry_delay > 0:
            await asyncio.sleep(retry_delay)

    if failed_count > 0:
        logger.warning(
            "%d out of %d segments failed to translate; original text used as fallback.",
            failed_count,
            total,
        )

    return translated_segments, total_characters


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Translation with Retry
# ─────────────────────────────────────────────────────────────────────────────


def _translate_with_retry(
    translator: Any,
    text: str,
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> str:
    """
    Translate a single text string with exponential backoff retry.

    Parameters
    ----------
    translator : GoogleTranslator
        The translator instance.
    text : str
        Text to translate.
    max_retries : int
        Maximum number of retry attempts.
    base_delay : float
        Base delay in seconds for exponential backoff.

    Returns
    -------
    str
        The translated text.

    Raises
    ------
    TranslationError
        If all retries are exhausted.
    """
    if not text or not text.strip():
        return text

    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            # Google Translate has a character limit per request (~5000)
            if len(text) > 4500:
                return _translate_long_text(translator, text)

            result = translator.translate(text)

            if result is None:
                raise TranslationError("Translator returned None")

            return str(result)

        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                delay = base_delay * (2**attempt)
                logger.debug(
                    "Translation attempt %d/%d failed (%s); retrying in %.1fs…",
                    attempt + 1,
                    max_retries + 1,
                    exc,
                    delay,
                )
                time.sleep(delay)
            else:
                logger.error(
                    "Translation failed after %d attempts: %s",
                    max_retries + 1,
                    exc,
                )

    raise TranslationError(
        f"Translation failed after {max_retries + 1} attempts: {last_error}"
    )


def _translate_long_text(
    translator: Any,
    text: str,
    chunk_size: int = 4000,
) -> str:
    """
    Split long text into chunks and translate each chunk separately.

    Tries to split on sentence boundaries (periods, newlines) to
    preserve context.

    Parameters
    ----------
    translator : GoogleTranslator
        The translator instance.
    text : str
        Long text to translate.
    chunk_size : int
        Maximum characters per chunk.

    Returns
    -------
    str
        The combined translated text.
    """
    chunks = _split_text(text, chunk_size)
    translated_chunks: list[str] = []

    for chunk in chunks:
        result = translator.translate(chunk)
        if result:
            translated_chunks.append(str(result))
        else:
            translated_chunks.append(chunk)

        # Small delay between chunks
        time.sleep(0.2)

    return " ".join(translated_chunks)


def _split_text(text: str, max_length: int) -> list[str]:
    """
    Split text into chunks of at most *max_length* characters.

    Tries to split on sentence boundaries first, then on word boundaries,
    and finally on character boundaries as a last resort.
    """
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text

    # Sentence-ending characters (priority order)
    sentence_delimiters = [".\n", ".\r\n", ". ", "。", "！", "？", "! ", "? ", "\n"]

    while len(remaining) > max_length:
        # Try to find a good split point
        split_pos = -1

        for delimiter in sentence_delimiters:
            # Search backwards from max_length for a delimiter
            pos = remaining.rfind(delimiter, 0, max_length)
            if pos > max_length // 3:  # don't split too early
                split_pos = pos + len(delimiter)
                break

        if split_pos <= 0:
            # Fall back to word boundary
            pos = remaining.rfind(" ", 0, max_length)
            if pos > max_length // 3:
                split_pos = pos + 1
            else:
                # Last resort: hard cut at max_length
                split_pos = max_length

        chunk = remaining[:split_pos].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_pos:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Translation Cache
# ─────────────────────────────────────────────────────────────────────────────


def _cache_key(source_lang: str, target_lang: str, text: str) -> tuple[str, str, str]:
    """Generate a cache key for a translation."""
    text_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
    return (source_lang, target_lang, text_hash)


def _cache_get(source_lang: str, target_lang: str, text: str) -> str | None:
    """Look up a translation in the cache."""
    key = _cache_key(source_lang, target_lang, text)
    return _translation_cache.get(key)


def _cache_put(source_lang: str, target_lang: str, text: str, translated: str) -> None:
    """Store a translation in the cache."""
    # Evict oldest entries if cache is too large
    if len(_translation_cache) >= _CACHE_MAX_SIZE:
        # Remove roughly 20% of entries (oldest first — dicts are ordered in Python 3.7+)
        to_remove = _CACHE_MAX_SIZE // 5
        keys_to_remove = list(_translation_cache.keys())[:to_remove]
        for k in keys_to_remove:
            _translation_cache.pop(k, None)
        logger.debug("Evicted %d entries from translation cache", to_remove)

    key = _cache_key(source_lang, target_lang, text)
    _translation_cache[key] = translated


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Copy Segments (same-language shortcut)
# ─────────────────────────────────────────────────────────────────────────────


def _copy_segments_as_translated(segments: list[Segment]) -> list[Segment]:
    """
    Return a copy of *segments* where each segment's ``translated_text``
    is set to its ``text``.  Used when source and target language are the
    same, so no actual translation is needed.
    """
    result: list[Segment] = []
    for seg in segments:
        result.append(
            Segment(
                id=seg.id,
                start=seg.start,
                end=seg.end,
                text=seg.text,
                translated_text=seg.text,
                speaker=seg.speaker,
                confidence=seg.confidence,
            )
        )
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Internal — Language Code Normalisation
# ─────────────────────────────────────────────────────────────────────────────


def _normalise_lang_code(code: str) -> str:
    """
    Normalise a language code to the format expected by deep-translator.

    - Lowercases the code.
    - Maps common full-name aliases to ISO 639-1 codes.
    - Keeps ``"auto"`` as-is for auto-detection.
    """
    if not code:
        return "auto"

    code = code.strip().lower()

    if code in ("auto", "auto-detect", "detect"):
        return "auto"

    # Map full names to codes
    _name_to_code = {
        "thai": "th",
        "english": "en",
        "chinese": "zh-CN",
        "chinese (simplified)": "zh-CN",
        "chinese (traditional)": "zh-TW",
        "japanese": "ja",
        "korean": "ko",
        "vietnamese": "vi",
        "spanish": "es",
        "french": "fr",
        "german": "de",
        "portuguese": "pt",
        "russian": "ru",
        "arabic": "ar",
        "hindi": "hi",
        "indonesian": "id",
        "malay": "ms",
        "italian": "it",
        "dutch": "nl",
        "polish": "pl",
        "turkish": "tr",
        "swedish": "sv",
        "danish": "da",
        "norwegian": "no",
        "finnish": "fi",
        "czech": "cs",
        "hungarian": "hu",
        "romanian": "ro",
        "ukrainian": "uk",
        "greek": "el",
        "hebrew": "he",
        "filipino": "tl",
        "tagalog": "tl",
        "burmese": "my",
        "cambodian": "km",
        "khmer": "km",
        "lao": "lo",
        "bengali": "bn",
        "tamil": "ta",
        "telugu": "te",
        "urdu": "ur",
        "farsi": "fa",
        "persian": "fa",
    }

    return _name_to_code.get(code, code)
