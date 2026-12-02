from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (UTF-8). Không sửa dữ liệu."""

    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _found(answer: str, expected: list[str]) -> int:
    folded = _fold(answer)
    return sum(1 for item in expected if _fold(item) in folded)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 = đủ mọi chuỗi kỳ vọng, 0.5 = một phần, 0 = không có (hoặc expected rỗng)."""

    if not expected:
        return 0.0
    hit = _found(answer, expected)
    return 1.0 if hit == len(expected) else 0.5 if hit else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality 0-5 = 4 * (tỉ lệ chuỗi kỳ vọng xuất hiện) + 1 điểm gọn (có nội dung đúng và <= 300 ký tự).

    Chỉ là so khớp chuỗi: không kiểm tra ngữ nghĩa, không phát hiện fact cũ sai nằm cạnh fact đúng.
    """

    if not (answer or "").strip() or not expected:
        return 0.0
    coverage = _found(answer, expected) / len(expected)
    concise = 1.0 if coverage > 0 and len(answer) <= 300 else 0.0
    return round(4 * coverage + concise, 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Mỗi conversation: nạp turns vào một thread riêng, rồi mỗi câu recall hỏi trong một thread mới."""

    users = list(dict.fromkeys(c["user_id"] for c in conversations))
    size_before = sum(agent.memory_file_size(u) for u in users)
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []
    for conv in conversations:
        train = f"{agent_name}:{conv['id']}:train"
        threads.append(train)
        for turn in conv["turns"]:
            agent.reply(conv["user_id"], train, turn)
        for idx, item in enumerate(conv.get("recall_questions", [])):
            thread = f"{agent_name}:{conv['id']}:recall-{idx}"
            threads.append(thread)
            # Chỉ đưa câu hỏi cho agent; expected_contains chỉ dùng để chấm bên dưới.
            answer = agent.reply(conv["user_id"], thread, item["question"])["response"]
            recalls.append(recall_points(answer, item["expected_contains"]))
            qualities.append(heuristic_quality(answer, item["expected_contains"]))
    size_after = sum(agent.memory_file_size(u) for u in users)
    count = max(len(recalls), 1)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recalls) / count, 4),
        response_quality=round(sum(qualities) / count, 2),
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với 6 chỉ số."""

    lines = [
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.agent_name} | {r.agent_tokens_only} | {r.prompt_tokens_processed} | {r.recall_score:.2f} "
            f"| {r.response_quality:.2f} | {r.memory_growth_bytes} | {r.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, path: Path, base_config) -> str:
    """Mỗi suite: state tạm mới, hai agent mới, cùng dataset theo cùng thứ tự."""

    conversations = load_conversations(path)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        config = replace(base_config, state_dir=Path(tmp))
        rows = [
            run_agent_benchmark("Baseline", BaselineAgent(config, force_offline=True), conversations, config),
            run_agent_benchmark("Advanced", AdvancedAgent(config, force_offline=True), conversations, config),
        ]
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"## {title} ({len(conversations)} conversation, {turns} lượt, {recalls} câu recall)\n\n{format_rows(rows)}"


def main() -> None:
    """Chạy Standard và Long-Context Stress cho Baseline và Advanced."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    config = load_config(Path(__file__).resolve().parents[2])
    print(_run_suite("Standard", config.data_dir / "conversations.json", config))
    print()
    print(_run_suite("Long-Context Stress", config.data_dir / "advanced_long_context.json", config))


if __name__ == "__main__":
    main()
