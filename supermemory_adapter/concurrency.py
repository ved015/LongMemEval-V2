"""Bounded concurrency primitives (plan sections 11.1, 11.4).

A single process-wide :class:`RequestLimiter` caps in-flight HTTP requests
across upload, status-poll, and search calls for every container. It adapts
downward under pressure (HTTP 429 / repeated 5xx / Retry-After) and recovers
gradually, but never exceeds the configured cap.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterator


class RequestLimiter:
    """Global in-flight request cap with adaptive backpressure.

    - ``max_in_flight`` is the hard configured cap; the effective cap starts
      there and halves on pressure signals, recovering by one slot after a
      streak of successes.
    - ``Retry-After`` responses set a global not-before time honored by every
      subsequent acquire.
    """

    RECOVERY_SUCCESS_STREAK = 20

    def __init__(
        self,
        max_in_flight: int,
        *,
        event_logger: Callable[[str, dict], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_in_flight < 1:
            raise ValueError("max_in_flight must be >= 1")
        self.max_in_flight = max_in_flight
        self._effective_cap = max_in_flight
        self._in_flight = 0
        self._success_streak = 0
        self._not_before = 0.0
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._event_logger = event_logger
        self._clock = clock
        self._sleeper = sleeper
        self._throttle_events = 0
        self._peak_in_flight = 0

    # ------------------------------------------------------------------

    @contextmanager
    def slot(self) -> Iterator[None]:
        self._acquire()
        try:
            yield
        finally:
            self._release()

    def _acquire(self) -> None:
        with self._condition:
            while self._in_flight >= self._effective_cap:
                self._condition.wait(timeout=1.0)
            self._in_flight += 1
            self._peak_in_flight = max(self._peak_in_flight, self._in_flight)
            wait_for = self._not_before - self._clock()
        if wait_for > 0:
            self._sleeper(wait_for)

    def _release(self) -> None:
        with self._condition:
            self._in_flight -= 1
            self._condition.notify()

    # ------------------------------------------------------------------
    # Pressure signals

    def record_success(self) -> None:
        with self._condition:
            self._success_streak += 1
            if (
                self._success_streak >= self.RECOVERY_SUCCESS_STREAK
                and self._effective_cap < self.max_in_flight
            ):
                self._effective_cap += 1
                self._success_streak = 0
                self._log("limiter_recovered", {"effective_cap": self._effective_cap})
                self._condition.notify_all()

    def record_pressure(
        self,
        *,
        reason: str,
        retry_after_seconds: float | None = None,
    ) -> None:
        """Halve the effective cap (never below 1) and honor Retry-After."""
        with self._condition:
            self._success_streak = 0
            new_cap = max(1, self._effective_cap // 2)
            if new_cap != self._effective_cap:
                self._effective_cap = new_cap
            if retry_after_seconds is not None and retry_after_seconds > 0:
                candidate = self._clock() + retry_after_seconds
                self._not_before = max(self._not_before, candidate)
            self._throttle_events += 1
            self._log(
                "limiter_pressure",
                {
                    "reason": reason,
                    "effective_cap": self._effective_cap,
                    "retry_after_seconds": retry_after_seconds,
                },
            )

    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "configured_cap": self.max_in_flight,
                "effective_cap": self._effective_cap,
                "in_flight": self._in_flight,
                "peak_in_flight": self._peak_in_flight,
                "throttle_events": self._throttle_events,
            }

    def _log(self, event: str, details: dict) -> None:
        if self._event_logger is not None:
            try:
                self._event_logger(event, details)
            except Exception:
                pass


class StopFlag:
    """Cooperative cancellation shared by ingestion workers (plan 13.3)."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def set(self) -> None:
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def raise_if_set(self) -> None:
        if self._event.is_set():
            raise KeyboardInterrupt("Ingestion interrupted; state was checkpointed")
