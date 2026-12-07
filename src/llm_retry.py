import random
import threading
import time
from collections import deque


def log_retry(message):
    try:
        from tqdm.auto import tqdm

        tqdm.write(message)
    except ImportError:
        print(message, flush=True)


class RetryCooldown:
    def __init__(self, threshold=0, window_seconds=60.0, cooldown_seconds=60.0):
        self.threshold = threshold
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._error_times = deque()
        self._cooldown_until = 0.0
        self._cooldown_log_generation = 0
        self._last_wait_log_generation = 0

    def wait_if_needed(self, label="LLM request"):
        if self.threshold <= 0 or self.cooldown_seconds <= 0:
            return
        while True:
            with self._lock:
                wait_seconds = self._cooldown_until - time.monotonic()
                should_log = (
                    wait_seconds > 0
                    and self._cooldown_log_generation
                    != self._last_wait_log_generation
                )
                if should_log:
                    self._last_wait_log_generation = self._cooldown_log_generation
            if wait_seconds <= 0:
                return
            if should_log:
                log_retry(
                    f"{label} cooling down for {wait_seconds:.1f}s after repeated "
                    "connection errors"
                )
            time.sleep(wait_seconds)

    def record_error(self, exc, label="LLM request"):
        if self.threshold <= 0 or self.cooldown_seconds <= 0:
            return
        if not is_connection_error(exc):
            return
        now = time.monotonic()
        with self._lock:
            if now < self._cooldown_until:
                return
            cutoff = now - self.window_seconds
            while self._error_times and self._error_times[0] < cutoff:
                self._error_times.popleft()
            self._error_times.append(now)
            if len(self._error_times) < self.threshold:
                return
            cooldown_until = now + self.cooldown_seconds
            if cooldown_until <= self._cooldown_until:
                return
            self._cooldown_until = cooldown_until
            self._cooldown_log_generation += 1
            self._error_times.clear()
        log_retry(
            f"{label} global cooldown {self.cooldown_seconds:.1f}s after "
            f"{self.threshold} connection errors in {self.window_seconds:.1f}s"
        )


def is_connection_error(exc):
    if type(exc).__name__ == "APIConnectionError":
        return True
    status_code = getattr(exc, "status_code", None)
    return status_code == 429 or (isinstance(status_code, int) and status_code >= 500)


def run_with_retries(
    fn,
    retries=2,
    retry_sleep=1.0,
    retry_sleep_max=30.0,
    label="LLM request",
    cooldown=None,
):
    last_error = None
    retry_count = max(retries, 0)
    for attempt in range(retry_count + 1):
        try:
            if cooldown is not None:
                cooldown.wait_if_needed(label=label)
            return fn()
        except Exception as exc:
            last_error = exc
            if attempt >= retry_count:
                break
            if cooldown is not None:
                cooldown.record_error(exc, label=label)
            sleep_seconds = min(retry_sleep_max, retry_sleep * (2**attempt))
            sleep_seconds += random.uniform(0.0, min(1.0, sleep_seconds * 0.1))
            log_retry(
                f"{label} retry {attempt + 1}/{retry_count} "
                f"after {type(exc).__name__}: {exc}"
            )
            time.sleep(sleep_seconds)
    raise last_error
