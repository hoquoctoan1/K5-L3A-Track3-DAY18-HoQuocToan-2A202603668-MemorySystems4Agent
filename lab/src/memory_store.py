from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

try:  # chạy được cả khi import như package lẫn như module rời
    from .vi_text import find_known_locations, normalize_text, split_sentences
except ImportError:  # pragma: no cover
    from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Ước lượng token: ~4 ký tự = 1 token, làm tròn lên; rỗng/chỉ khoảng trắng = 0."""

    text = (text or "").strip()
    if not text:
        return 0
    return math.ceil(len(text) / 4)


_SAFE_ID = re.compile(r"^\w[\w.\-]{0,63}$")
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


@dataclass
class UserProfileStore:
    """Lưu hồ sơ bền vững: mỗi user một file `<root_dir>/<user>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        uid = normalize_text(str(user_id))
        # Chỉ nhận ID "phẳng": cấm / \ : và "..", nên không thể thoát khỏi root_dir.
        if not _SAFE_ID.match(uid) or uid.endswith(".") or uid.casefold() in _RESERVED:
            raise ValueError(f"user_id không an toàn: {user_id!r}")
        folder = uid
        if uid != uid.casefold():
            # Windows/macOS không phân biệt hoa-thường: 'Bob' và 'bob' sẽ chung thư mục.
            # Gắn hash để hai user hợp lệ khác nhau luôn có file khác nhau.
            folder = f"{uid}-{hashlib.sha1(uid.encode('utf-8')).hexdigest()[:8]}"
        path = self.root_dir / folder / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError(f"user_id thoát khỏi thư mục profile: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        with path.open("r", encoding="utf-8", newline="") as fh:
            return fh.read()

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fh:
            fh.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0


# ---------------------------------------------------------------- trích fact

_QUESTION_HINT = re.compile(r"(là gì|ở đâu|là ai|phải không|nhớ lại xem|nhắc lại|có biết|bạn có thể)", re.I)
_NOISE_HINT = re.compile(r"(đùa|đi họp|họp ở|công tác|du lịch|đi chơi|ví dụ cũ|giả sử|thăm)", re.I)
_NEG_BEFORE = re.compile(r"(?:không còn|chứ không|không phải|không sống|đừng)(?:\s+\w+){0,2}\s*$", re.I)
_LOC_PREP = re.compile(r"(?:ở|tại|sang|về)\s+$", re.I)
_TITLE = re.compile(
    r"(?:làm|là|sang|thành)\s+((?:[A-Za-z0-9+\-]+\s+){0,2}"
    r"(?:engineer|developer|manager|scientist|analyst|designer|architect))(?!\w)",
    re.I,
)
_NAME = (
    re.compile(r"(?:mình|tôi|tớ|em)\s+tên\s+là\s+([^,.!?;]+)", re.I),
    re.compile(r"tên\s+(?:của\s+)?(?:mình|tôi)\s+là\s+([^,.!?;]+)", re.I),
)
_DRINK_LEX = ("cà phê sữa đá", "cà phê sữa", "cà phê đen", "cà phê", "trà sữa", "trà đá", "trà", "bia", "nước cam", "sinh tố")
_FOOD_LEX = ("mì Quảng", "phở", "bún bò", "bún chả", "bánh mì", "cơm tấm", "cơm gà")
_INTEREST_LEX = re.compile(
    r"(?<!\w)(AI ứng dụng|AI agent|Python|AI|RAG|MLOps|machine learning|data science)(?!\w)")
_PET = re.compile(
    r"(?:nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?|con\s+)(\S+)\s+tên\s+([^\s.,;!?]+)", re.I)


def _is_question(sentence: str) -> bool:
    return sentence.rstrip().endswith("?") or bool(_QUESTION_HINT.search(sentence))


def _first_after(sentence: str, lexicon: tuple[str, ...], verb: str) -> str | None:
    pattern = verb + r"\s+(" + "|".join(re.escape(x) for x in lexicon) + r")(?!\w)"
    m = re.search(pattern, sentence, re.I)
    return m.group(1) if m else None


def _location_in_clause(clause: str) -> str | None:
    found = None
    for loc, pos in find_known_locations(clause):
        prefix = clause[:pos]
        prep = _LOC_PREP.search(prefix)
        if not prep or _NEG_BEFORE.search(prefix[: prep.start()]):
            continue  # không có "ở/tại/sang" hoặc bị phủ định ("không còn ở ...")
        found = loc  # lấy địa danh hợp lệ cuối cùng trong câu (thường là bản mới)
    return found


def _profession_in_clause(clause: str) -> str | None:
    found = None
    for m in _TITLE.finditer(clause):
        if _NEG_BEFORE.search(clause[: m.start()]):
            continue
        found = normalize_text(m.group(1))
    return found


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích fact ổn định từ tin nhắn; bỏ câu hỏi, nhiễu; ưu tiên bản đính chính."""

    facts: dict[str, str] = {}
    styles: list[str] = []
    interests: list[str] = []
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        low = sentence.casefold()

        for rx in _NAME:
            m = rx.search(sentence)
            if m:
                facts["name"] = re.split(r"\s+(?:và|nhưng)\s+", m.group(1).strip())[0].strip()
                break

        for clause in (normalize_text(c) for c in re.split(r"[,;]", sentence)):
            if _NOISE_HINT.search(clause):
                continue
            loc = _location_in_clause(clause)
            if loc:
                facts["location"] = loc
            job = _profession_in_clause(clause)
            if job:
                facts["profession"] = job

        m = re.search(r"đồ uống yêu thích(?:\s+của\s+mình)?\s+là\s+([^,.!?;]+)", sentence, re.I)
        drink = m.group(1).strip() if m else _first_after(sentence, _DRINK_LEX, "uống")
        if drink:
            facts["favorite_drink"] = drink
        m = re.search(r"món ăn yêu thích(?:\s+của\s+mình)?\s+là\s+([^,.!?;]+)", sentence, re.I)
        food = m.group(1).strip() if m else _first_after(sentence, _FOOD_LEX, "ăn")
        if food:
            facts["favorite_food"] = food

        m = _PET.search(sentence)
        if m:
            facts["pet"] = f"{m.group(1)} tên {m.group(2)}"

        if re.search(r"(thích|quan tâm|đam mê)", low) and "không thích" not in low:
            interests += [x for x in _INTEREST_LEX.findall(sentence) if x not in interests]

        if re.search(r"(trả lời|giải thích|trình bày|style)", low):
            if "ngắn gọn" in low or re.search(r"(?<!\w)ngắn(?!\w)", low):
                styles.append("ngắn gọn")
            m = re.search(r"(\d+)\s*bullet", low)
            if m:
                styles.append(f"{m.group(1)} bullet")
            elif "bullet" in low:
                styles.append("bullet")
            if "ví dụ thực tế" in low or "ví dụ thực chiến" in low:
                styles.append("có ví dụ thực tế")

    if interests:
        facts["interests"] = ", ".join(interests)
    if styles:
        facts["response_style"] = ", ".join(dict.fromkeys(styles))
    return facts


# ------------------------------------------------------------------ summary

_GIST_CHARS = 60


_ADDITIVE_FIELDS = ("interests", "response_style")  # tích lũy; các field còn lại: bản mới thay bản cũ


def merge_profile_facts(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """Gộp fact mới vào fact cũ: field đơn trị bị thay (correction), sở thích/style được cộng dồn."""

    merged = dict(old)
    for key, value in new.items():
        if key in _ADDITIVE_FIELDS and merged.get(key):
            items = [x.strip() for x in merged[key].split(",")] + [x.strip() for x in value.split(",")]
            items = list(dict.fromkeys(x for x in items if x))
            # bỏ mục chung chung nếu đã có mục cụ thể hơn ("bullet" khi đã có "3 bullet")
            merged[key] = ", ".join(x for x in items if not any(x != y and x in y for y in items))
        else:
            merged[key] = value
    return merged


def _fold_into(facts: dict[str, str], gists: list[str], messages: list[dict[str, str]], max_items: int) -> None:
    """Gộp `messages` vào (facts, gists) tại chỗ. Fact sau ghi đè fact trước cùng field."""

    for msg in messages:
        if msg.get("role") != "user":
            continue  # fact về người dùng chỉ nằm ở lời user
        found = extract_profile_updates(msg.get("content", ""))
        if found:
            facts.update(merge_profile_facts(facts, found))
            continue
        for sentence in split_sentences(msg.get("content", "")):
            if not _is_question(sentence):
                gist = sentence[:_GIST_CHARS]
                if not gists or gists[-1] != gist:
                    gists.append(gist)
                break
    del gists[:-max_items]  # chỉ giữ vài ý gần nhất nên summary không phình mãi


def _render_summary(facts: dict[str, str], gists: list[str]) -> str:
    parts = []
    if facts:
        parts.append("Fact: " + "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()))
    if gists:
        parts.append("Ý chính: " + " | ".join(gists))
    return "\n".join(parts)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt message cũ: fact ổn định (mới đè cũ) + tối đa `max_items` ý chính ngắn."""

    facts: dict[str, str] = {}
    gists: list[str] = []
    _fold_into(facts, gists, messages, max_items)
    return _render_summary(facts, gists)


@dataclass
class CompactMemoryManager:
    """Short-term memory theo thread: giữ `keep_messages` gần nhất, nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0, "facts": {}, "gists": []}
        return self.state[thread_id]

    def _tokens(self, st: dict[str, object]) -> int:
        return estimate_tokens(st["summary"]) + sum(estimate_tokens(m["content"]) for m in st["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        st = self._thread(thread_id)
        st["messages"].append({"role": role, "content": content})
        cut = len(st["messages"]) - self.keep_messages
        if cut > 0 and self._tokens(st) > self.threshold_tokens:  # có phần cũ thật sự để nén
            old, st["messages"] = st["messages"][:cut], st["messages"][cut:]
            _fold_into(st["facts"], st["gists"], old, 6)  # summary cũ nằm sẵn trong facts/gists
            st["summary"] = _render_summary(st["facts"], st["gists"])
            st["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        st = self.state.get(thread_id)
        if st is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {"messages": [dict(m) for m in st["messages"]], "summary": st["summary"],
                "compactions": st["compactions"]}

    def compaction_count(self, thread_id: str) -> int:
        st = self.state.get(thread_id)
        return int(st["compactions"]) if st else 0


# ------------------------------------------------- trả lời từ fact (dùng chung)

_ASK_FIELDS = (  # (field, regex nhận biết câu hỏi nhắc tới field đó)
    ("name", r"(?<!\w)tên(?!\w)|là ai"),
    ("location", r"(?<!\w)ở(?!\w)|nơi ở|sống"),
    ("profession", r"nghề|công việc"),
    ("response_style", r"style|trả lời"),
    ("interests", r"quan tâm|sở thích"),
    ("favorite_drink", r"đồ uống|uống"),
    ("favorite_food", r"món ăn"),
    ("pet", r"nuôi|thú cưng|con gì"),
)


def facts_from_messages(messages: list[dict[str, str]]) -> dict[str, str]:
    """Gom fact từ lời của user theo thứ tự thời gian (correction thay fact cũ)."""

    facts: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "user":
            facts = merge_profile_facts(facts, extract_profile_updates(msg.get("content", "")))
    return facts


def answer_from_facts(facts: dict[str, str], question: str) -> str:
    """Trả lời xác định: chỉ nêu giá trị HIỆN TẠI của các field mà câu hỏi nhắc tới."""

    text = normalize_text(question).casefold()
    if not (_is_question(question) or re.search(r"tóm tắt|cho biết|liệt kê", text)):
        return "Mình đã ghi nhận."
    asked = [f for f, rx in _ASK_FIELDS if re.search(rx, text)]
    if not asked:
        return "Bạn muốn mình nhắc lại thông tin nào?"
    parts = [
        f"{PROFILE_FIELDS[f]}: {facts[f]}" if f in facts else f"chưa biết {PROFILE_FIELDS[f].lower()}"
        for f in asked
    ]
    return "; ".join(parts) + "."
