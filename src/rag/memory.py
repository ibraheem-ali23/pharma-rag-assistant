"""Lightweight per-session conversation memory (last N turns) used for coreference resolution."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class Turn:
    user: str
    answer: str
    drugs: tuple[str, ...]
    intent: str
    language: str
    upload_ids: tuple[str, ...] = ()  # uploaded leaflet(s) the turn was answered from first


class ConversationMemory:
    def __init__(self, max_turns: int = 5) -> None:
        self.max_turns = max_turns
        self._sessions: dict[str, deque[Turn]] = {}
        self._lock = Lock()

    def history(self, session_id: str) -> list[Turn]:
        with self._lock:
            return list(self._sessions.get(session_id, ()))

    def add(self, session_id: str, turn: Turn) -> None:
        with self._lock:
            self._sessions.setdefault(session_id, deque(maxlen=self.max_turns)).append(turn)

    def last_drugs(self, session_id: str) -> list[str]:
        """Drugs of the most recent turn that had any (the conversation's current 'topic')."""
        for turn in reversed(self.history(session_id)):
            if turn.drugs:
                return list(turn.drugs)
        return []

    def last_uploads(self, session_id: str) -> list[str]:
        """Uploaded leaflets of the most recent turn that had drugs (kept for follow-ups about that drug)."""
        for turn in reversed(self.history(session_id)):
            if turn.drugs:
                return list(turn.upload_ids)
        return []

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
