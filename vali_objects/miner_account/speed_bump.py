"""
A miner's speed bump: while it is on, every request the miner sends is held for the speed bump delay before it is
processed. The mothership turns it on, from the markout score or by an admin, and only an admin turns it off.
"""
from dataclasses import asdict, dataclass, fields
from typing import Optional

SPEED_BUMP_SOURCES = ("markout", "admin")


@dataclass(frozen=True)
class SpeedBump:
    on: bool
    changed_ms: int  # when it was last turned on or off; the later record wins on every validator
    source: str  # what turned it on or off: "markout" (the markout score) or "admin"

    def __post_init__(self):
        if not isinstance(self.on, bool) or isinstance(self.changed_ms, bool) or self.source not in SPEED_BUMP_SOURCES:
            raise ValueError(f"Invalid speed bump: {self}")
        object.__setattr__(self, "changed_ms", int(self.changed_ms))
        if self.changed_ms <= 0:
            raise ValueError(f"Invalid speed bump: {self}")

    def supersedes(self, other: Optional["SpeedBump"]) -> bool:
        """Whether this record replaces `other`, the one held: the later change wins."""
        return other is None or self.changed_ms > other.changed_ms

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SpeedBump":
        """Unknown keys are ignored, so a record written by a later version still loads."""
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})
