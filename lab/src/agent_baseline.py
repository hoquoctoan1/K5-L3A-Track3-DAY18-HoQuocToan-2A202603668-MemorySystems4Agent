from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, facts_from_messages
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[tuple[str, str], SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _session(self, user_id: str, thread_id: str) -> SessionState:
        # Khóa theo (user, thread): hai user trùng tên thread vẫn không dùng chung lịch sử.
        return self.sessions.setdefault((user_id, thread_id), SessionState())

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Offline xác định; nếu có live agent (bonus) thì dùng nhánh live."""

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode là phần bonus, chưa triển khai.")
        return self._reply_offline(thread_id, message, user_id)

    def _threads(self, thread_id: str):
        return [st for key, st in self.sessions.items() if key[1] == thread_id]

    def token_usage(self, thread_id: str) -> int:
        return sum(st.token_usage for st in self._threads(thread_id))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(st.prompt_tokens_processed for st in self._threads(thread_id))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "") -> dict[str, Any]:
        """Chỉ dùng lịch sử của đúng thread này; không đọc/ghi User.md."""

        session = self._session(user_id, thread_id)
        session.messages.append({"role": "user", "content": message})
        # Prompt của lượt này = toàn bộ lịch sử thread (gồm tin hiện tại đúng một lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        response = answer_from_facts(facts_from_messages(session.messages), message)
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
