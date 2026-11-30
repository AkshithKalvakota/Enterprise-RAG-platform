import re
import time
from datetime import datetime, timedelta

from utils.logger import setup_logger

logger = setup_logger()

# Text found in Gemini errors that mean "busy, try again shortly"
_BUSY_MARKERS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "TIMEOUT", "TIMED OUT", "DEADLINE")
# Quota errors say how long to wait, e.g. "Please retry in 6.342s" or "'retryDelay': '6s'"
_SUGGESTED_DELAY = re.compile(r"retry in ([\d.]+)s|retryDelay'?:\s*'?([\d.]+)s", re.IGNORECASE)
MAX_DELAY_SECONDS = 60
# Free-tier quotas are counted per minute, so a short retry after a 429 just fails again
QUOTA_MIN_DELAY_SECONDS = 20


def is_model_busy_error(error: Exception) -> bool:
    """True for errors that mean "try again shortly": overloaded, quota exceeded, timeout."""
    text = str(error).upper()
    return any(marker in text for marker in _BUSY_MARKERS)


def is_quota_error(error: Exception) -> bool:
    """True when a quota was used up (HTTP 429), not just a busy model."""
    text = str(error).upper()
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def is_daily_quota_error(error: Exception) -> bool:
    """
    True when the *daily* free-tier quota is used up (the quota id contains "PerDay",
    e.g. EmbedContentRequestsPerDayPerProjectPerModel-FreeTier). Retrying can't help:
    it only resets once a day.
    """
    return is_quota_error(error) and "PERDAY" in str(error).upper().replace(" ", "")


def daily_quota_reset_time() -> str:
    """When Google's free daily quotas reset (midnight US Pacific time), in Indian time."""
    try:
        from zoneinfo import ZoneInfo
        pacific = datetime.now(ZoneInfo("America/Los_Angeles"))
        reset = (pacific + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return reset.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%I:%M %p IST").lstrip("0")
    except Exception:
        return "midnight US Pacific time"


def daily_limit_message(what: str) -> str:
    return (f"Today's free limit for {what} has been reached, so this can't be done right now. "
            f"It resets at {daily_quota_reset_time()}.")


def _delay_for(error: Exception, attempt: int, base_delay: float) -> float:
    match = _SUGGESTED_DELAY.search(str(error))
    suggested = float(match.group(1) or match.group(2)) if match else 0
    backoff = base_delay * (2 ** (attempt - 1))  # 2s, 4s, 8s, ...
    if is_quota_error(error):
        # Wait long enough for the per-minute window to refill: 20s, 40s, 60s, ...
        backoff = max(backoff, QUOTA_MIN_DELAY_SECONDS * attempt)
    return min(max(backoff, suggested), MAX_DELAY_SECONDS)


def call_with_retry(fn, *args, attempts: int = 4, base_delay: float = 2, **kwargs):
    """
    Calls fn, retrying only "busy" errors with growing waits (or the wait the API suggests).
    Any other error is raised immediately so real bugs are not hidden, and so is a used-up
    daily quota, because waiting minutes can't help with a limit that resets once a day.
    """
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == attempts or not is_model_busy_error(e) or is_daily_quota_error(e):
                raise
            delay = _delay_for(e, attempt, base_delay)
            logger.warning(f"Gemini busy (attempt {attempt}/{attempts}), retrying in {delay:.0f}s: {str(e)[:120]}")
            time.sleep(delay)
