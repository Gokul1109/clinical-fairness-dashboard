import time
from utils.logger import get_logger

logger = get_logger("retry")

def retry(fn, retries=3, delay=2, *args, **kwargs):
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            logger.warning(f"Attempt {attempt} failed: {e}")
            if attempt < retries:
                time.sleep(delay)
    logger.error(f"All {retries} attempts failed for {fn.__name__}")
    return None