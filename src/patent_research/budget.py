from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import monotonic, sleep

from .models import ResearchError


class BudgetExpired(ResearchError):
    pass


@dataclass
class TimeBudget:
    seconds: float
    clock: Callable[[], float] = monotonic
    delay: Callable[[float], None] = sleep
    started: float = field(init=False)
    finalizing: bool = False

    def __post_init__(self) -> None:
        self.started = self.clock()

    @property
    def elapsed(self) -> float:
        return max(0.0, self.clock() - self.started)

    def remaining(self, *, final: bool = False) -> float:
        reserve = min(120.0, self.seconds * 0.12) if not (final or self.finalizing) else 0.0
        return max(0.0, self.seconds - reserve - self.elapsed)

    def timeout(self, maximum: float) -> float:
        left = self.remaining()
        if left < 0.2:
            raise BudgetExpired("調査時間の上限に達しました。")
        return min(left, maximum)

    def pace(self, last_request: float | None, interval: float) -> float:
        wait = max(0.0, last_request + interval - self.clock()) if last_request is not None else 0.0
        if wait + 0.2 > self.remaining():
            raise BudgetExpired("調査時間の上限に達しました。")
        if wait:
            self.delay(wait)
        return self.clock()

    def backoff(self, retry_after: str, *, default: float, maximum: float = 30.0) -> bool:
        wait = default
        if retry_after:
            try:
                if retry_after.isascii() and retry_after.isdecimal():
                    wait = float(retry_after)
                else:
                    until = parsedate_to_datetime(retry_after)
                    if until.tzinfo:
                        wait = (until - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                pass
        wait = max(default, wait)
        if wait > maximum or wait + 1 >= self.remaining():
            return False
        self.delay(wait)
        return True
