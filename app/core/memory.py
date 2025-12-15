from typing import Dict, List

class MemoryStore:
    def __init__(self):
        self._sessions: Dict[str, List[str]] = {}
    def get(self, session_id: str) -> List[str]:
        return self._sessions.get(session_id, [])
    def add(self, session_id: str, message: str):
        msgs = self._sessions.get(session_id, [])
        msgs.append(message)
        self._sessions[session_id] = msgs

