from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
import re

from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    merge_profile_facts,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._memory_keys: dict[str, set[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Offline xác định; nhánh live (bonus) chưa triển khai."""

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode là phần bonus, chưa triển khai.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._memory_keys.get(thread_id, ()))

    # -- hồ sơ User.md ------------------------------------------------------

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        """Khóa compact memory theo (user, thread): hai user trùng tên thread không dùng chung lịch sử."""

        key = f"{len(user_id)}:{user_id}:{thread_id}"
        self._memory_keys.setdefault(thread_id, set()).add(key)
        return key

    def _profile_facts(self, user_id: str) -> dict[str, str]:
        """Đọc lại fact từ User.md (dòng `- <nhãn>: <giá trị>`); phần văn bản khác được bỏ qua."""

        by_label = {label: key for key, label in PROFILE_FIELDS.items()}
        facts: dict[str, str] = {}
        for line in self.profile_store.read_text(user_id).splitlines():
            m = re.match(r"^- ([^:]+): (.*)$", line)
            if m and m.group(1) in by_label:
                facts[by_label[m.group(1)]] = m.group(2).strip()
        return facts

    def _update_profile(self, user_id: str, updates: dict[str, str]) -> None:
        """Sửa đúng dòng của field đổi (correction), thêm dòng cho field mới, giữ nguyên phần còn lại."""

        if not updates:
            return
        if not self.profile_store.read_text(user_id):
            self.profile_store.write_text(user_id, "# User Profile\n")
        current = self._profile_facts(user_id)
        for key, value in updates.items():
            label = PROFILE_FIELDS[key]
            new_value = merge_profile_facts({key: current[key]} if key in current else {}, {key: value})[key]
            if key in current and current[key] == new_value:
                continue
            if key in current:
                self.profile_store.edit_text(user_id, f"- {label}: {current[key]}", f"- {label}: {new_value}")
            else:
                text = self.profile_store.read_text(user_id)
                sep = "" if text.endswith("\n") else "\n"
                self.profile_store.write_text(user_id, f"{text}{sep}- {label}: {new_value}\n")

    # -- lượt hội thoại -----------------------------------------------------

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._memory_key(user_id, thread_id)
        self._update_profile(user_id, extract_profile_updates(message))          # 1-2. trích fact -> User.md
        self.compact_memory.append(key, "user", message)                         # 3. append user
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)  # 4. đo prompt
        response = self._offline_response(user_id, thread_id, message)           # 5. sinh response
        self.compact_memory.append(key, "assistant", response)                   # 6. append assistant
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Prompt = User.md + summary + các message gần nhất (tin user hiện tại nằm trong đó một lần)."""

        ctx = self.compact_memory.context(self._memory_key(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(str(ctx["summary"]))
            + sum(estimate_tokens(m["content"]) for m in ctx["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời từ hồ sơ bền vững (giá trị hiện tại), nên vẫn đúng ở thread mới hay instance mới."""

        return answer_from_facts(self._profile_facts(user_id), message)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
