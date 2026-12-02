from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore, extract_profile_updates


def make_config(tmp_path: Path):
    """Config cô lập: state vào tmp_path, ngưỡng compact thấp để compact xảy ra nhanh."""

    return dataclasses.replace(
        load_config(),
        state_dir=tmp_path,
        compact_threshold_tokens=120,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, sửa theo correction, sửa tay, không lẫn user, chống thoát thư mục."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    assert agent.memory_file_size("an") == 0  # chưa có file thì kích thước 0

    agent.reply("an", "t1", "Mình tên là Lan Anh. Mình đang sống ở Đà Nẵng.")
    text = agent.profile_store.read_text("an")
    assert "- Tên: Lan Anh" in text and "- Nơi ở hiện tại: Đà Nẵng" in text
    size_before = agent.memory_file_size("an")
    assert size_before == len(text.encode("utf-8")) > 0

    # correction phải THAY dòng cũ, không được giữ cả hai giá trị
    agent.reply("an", "t1", "Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế.")
    text = agent.profile_store.read_text("an")
    assert "- Nơi ở hiện tại: Huế" in text
    assert "Đà Nẵng" not in text and text.count("Nơi ở hiện tại") == 1

    # nhiễu và câu hỏi không được ghi vào hồ sơ
    agent.reply("an", "t1", "Hà Nội chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("an", "t1", "Mình có sống ở Hà Nội không?")
    assert agent.profile_store.read_text("an") == text

    # edit_text: thay đúng một lần, không thấy thì trả False và không đổi file
    store = UserProfileStore(tmp_path / "profiles")
    assert store.edit_text("an", "Huế", "Đà Lạt") is True
    assert "Đà Lạt" in store.read_text("an")
    assert store.edit_text("an", "chuỗi không tồn tại", "x") is False
    store.write_text("an", "Huế và Huế")  # trùng lặp: chỉ thay lần xuất hiện đầu
    assert store.edit_text("an", "Huế", "Đà Lạt") is True
    assert store.read_text("an") == "Đà Lạt và Huế"

    # user khác không thấy hồ sơ của "an"
    assert store.read_text("binh") == ""
    with pytest.raises(ValueError):
        store.path_for("../../ngoai")


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài compact, giữ đúng message gần nhất, giữ fact cũ; thread khác không bị ảnh hưởng."""

    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("an", "dai", "Mình tên là Ngọc An.")
    filler = ""
    for i in range(12):
        filler = "Ghi chú kỹ thuật dài về hệ thống phần mềm và hạ tầng dữ liệu. " * 6 + str(i)
        agent.reply("an", "dai", filler)
    assert agent.compaction_count("dai") > 0
    assert agent.compaction_count("khac") == 0

    ctx = agent.compact_memory.context(agent._memory_key("an", "dai"))
    assert len(ctx["messages"]) == 2  # đúng keep_messages
    assert ctx["messages"][0] == {"role": "user", "content": filler}  # tin gần nhất còn nguyên văn
    assert "Ngọc An" in ctx["summary"]  # fact cũ không mất sau nhiều lần compact
    assert ctx["compactions"] == agent.compaction_count("dai")


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance mới + thread mới; Baseline thì không; user khác không bị lẫn."""

    config = make_config(tmp_path)
    old = AdvancedAgent(config, force_offline=True)
    base_old = BaselineAgent(config, force_offline=True)
    for agent in (old, base_old):
        agent.reply("an", "hoc", "Mình tên là Lan Anh. Mình đang sống ở Nha Trang. Mình làm data scientist.")
    old.reply("binh", "hoc", "Mình tên là Minh Khoa. Mình đang sống ở Huế.")

    question = "Tên mình, nơi mình đang sống và nghề của mình là gì?"
    fresh = AdvancedAgent(config, force_offline=True)  # instance mới, thread mới
    answer = fresh.reply("an", "thread-moi", question)["response"]
    assert "Lan Anh" in answer and "Nha Trang" in answer and "data scientist" in answer
    assert "Minh Khoa" not in answer and "Huế" not in answer  # không lẫn user

    base_answer = BaselineAgent(config, force_offline=True).reply("an", "thread-moi", question)["response"]
    assert "Lan Anh" not in base_answer and "Nha Trang" not in base_answer
    # cùng thread thì Baseline vẫn nhớ trong phiên
    assert "Lan Anh" in base_old.reply("an", "hoc", "Tên mình là gì?")["response"]
    assert base_old.memory_file_size("an") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced xử lý ít prompt hơn Baseline; thread ngắn thì Advanced đắt hơn (phí User.md)."""

    config = make_config(tmp_path)
    base, adv = BaselineAgent(config, force_offline=True), AdvancedAgent(config, force_offline=True)
    for index in range(30):
        text = "Bối cảnh kỹ thuật dài về một hệ thống phần mềm và quy trình vận hành. " * 5 + str(index)
        base.reply("an", "dai", text)
        adv.reply("an", "dai", text)
    assert adv.compaction_count("dai") > 0 and base.compaction_count("dai") == 0
    assert 0 < adv.prompt_token_usage("dai") < base.prompt_token_usage("dai")

    # đối chứng: thread ngắn có hồ sơ thì Advanced tốn prompt hơn Baseline (không compact để bù)
    base2, adv2 = BaselineAgent(config, force_offline=True), AdvancedAgent(config, force_offline=True)
    for agent in (base2, adv2):
        agent.reply("binh", "ngan", "Mình tên là Minh Khoa. Mình đang sống ở Huế.")
        agent.reply("binh", "ngan", "Xin chào")
    assert adv2.compaction_count("ngan") == 0
    assert adv2.prompt_token_usage("ngan") > base2.prompt_token_usage("ngan")


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Mình chuyển về Đà Lạt rồi.", {"location": "Đà Lạt"}),
        ("Mình đi công tác ở Tokyo tuần sau.", {}),
        ("Mình có làm backend engineer không?", {}),
        ("Giờ mình ở Huế chứ không còn ở Đà Nẵng.", {"location": "Huế"}),  # địa danh bị phủ định đứng sau
        ("Mình không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer.", {"profession": "MLOps engineer"}),
    ],
)
def test_extraction_outside_dataset(message: str, expected: dict) -> None:
    """Ca ngoài dataset: đổi nơi ở, nhiễu, câu hỏi, đính chính nghề."""

    assert extract_profile_updates(message) == expected
