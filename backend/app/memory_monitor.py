"""Centralized memory monitoring using psutil.

Provides a reusable utility to report process RSS (Resident Set Size) in MB
at key stages of the application lifecycle.
"""
import os
import sys

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


def get_rss_mb() -> float:
    """Return current process RSS in megabytes, or 0.0 if psutil unavailable."""
    if not HAS_PSUTIL:
        return 0.0
    try:
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


def log_rss(stage: str) -> None:
    """Log the current RSS at the given stage. Meant to be called at important
    points in the request lifecycle."""
    rss = get_rss_mb()
    logger_name = "ad_bloom.memory"
    import logging
    logger = logging.getLogger(logger_name)
    logger.info("MEMORY %s: %.1f MB", stage, rss)


# Optional: start-up snapshot
def snapshot(startup: bool = True) -> float:
    """Capture and optionally log the initial RSS. Returns RSS in MB."""
    rss = get_rss_mb()
    import logging
    logger = logging.getLogger("ad_bloom.memory")
    if startup:
        logger.info("MEMORY startup: %.1f MB", rss)
    return rss
