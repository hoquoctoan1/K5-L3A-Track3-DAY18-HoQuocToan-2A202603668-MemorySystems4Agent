# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Hồ Quốc Toản
- MSSV: 2A202603668
- Link repo và commit code đã chạy: https://github.com/hoquoctoan1/K5-L34-Track3-DAY18-HoQuocToan-2A202603668-MemorySystems4Agent — code đã chạy ở commit `d4406cf` (log trong `lab/results/` chạy lại trên đúng commit này, working tree sạch với `lab/src`, `lab/tests`, `report`)
- Môi trường: Python 3.13.7, Windows 11. Cài đặt: `python -m pip install -r lab/config/requirements.txt`. Chạy từ root repo:

```bash
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q   # lab/results/pytest-core.txt     (27 passed)
python lab/tools/test_lab.py lab/tests/student -q      # lab/results/pytest-student.txt  (9 passed)
python lab/src/benchmark.py                            # lab/results/benchmark.txt
python lab/tools/test_lab.py -q                        # toàn bộ: 56 passed
```

## Thiết kế CP1–CP3

**Ba lớp memory.**
1. *Short-term* (trong thread): `CompactMemoryManager.state[thread]["messages"]` của Advanced, hoặc `SessionState.messages` của Baseline. Khóa theo `(user, thread)` nên hai user trùng tên thread không lẫn lịch sử.
2. *Persistent* (`User.md`): `UserProfileStore` ghi `<state>/profiles/<user>/User.md`. Advanced đọc lại từ file ở mỗi lượt (`_profile_facts`), không giữ fact trong dict RAM, nên instance mới vẫn nhớ.
3. *Compact*: khi tổng token (summary + messages) vượt `threshold_tokens` và có message cũ, phần cũ được nén vào summary, `keep_messages` message cuối giữ nguyên văn.

**Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, rỗng = 0. Dùng chung cho ngưỡng compact, prompt và token.

**Định dạng hồ sơ**: markdown, mỗi fact một dòng `- <Nhãn>: <giá trị>` (nhãn lấy từ `PROFILE_FIELDS`). `_update_profile` chỉ sửa đúng dòng của field đổi bằng `edit_text` (correction thay giá trị cũ, không giữ cả hai), thêm dòng cho field mới và giữ nguyên phần văn bản khác trong file.

**Trích fact** (`extract_profile_updates`, regex + từ điển): bỏ câu hỏi (dấu `?` hoặc cụm như "là gì", "nhắc lại"); bỏ mệnh đề nhiễu ("đùa", "đi họp", "công tác"…); bỏ giá trị bị phủ định ("không còn ở…", "chứ không còn là…"); khi một câu có nhiều giá trị hợp lệ thì lấy giá trị cuối (bản đính chính). `interests` và `response_style` được cộng dồn (`merge_profile_facts`), các field đơn trị thì bản mới thay bản cũ.

**Compact**: `summarize_messages`/`_fold_into` giữ fact đã trích (mới đè cũ) và tối đa 6 ý chính, mỗi ý cắt 60 ký tự. Fact và ý chính nằm sẵn trong state của thread nên summary cũ không bị mất qua nhiều lần compact và không phình vô hạn.

**Tách user/thread và đường dẫn**: `path_for` chỉ nhận ID phẳng (`^\w[\w.\-]{0,63}$`, không kết thúc bằng dấu chấm, không phải tên thiết bị Windows), ném `ValueError` với `/`, `\`, `:`, `..`; còn kiểm tra `resolve().is_relative_to(root)`. ID có chữ hoa được gắn hash 8 ký tự để `Bob` và `bob` không dùng chung file trên hệ thống không phân biệt hoa thường.

**Baseline** (`agent_baseline.py`): chỉ dùng lịch sử đúng thread, không tạo `User.md`, `memory_file_size = 0`. **Advanced** (`agent_advanced.py`): mỗi lượt theo thứ tự trích fact → cập nhật `User.md` → append user → đo prompt → sinh response → append assistant → cộng counter. Cả hai dùng chung `answer_from_facts` (chỉ nêu giá trị hiện tại của field được hỏi), nên khác biệt đến từ nguồn fact, không phải từ cách sinh câu trả lời.

## Hai bảng benchmark CP4

Nguồn: `lab/results/benchmark.txt` (chạy hai lần, kết quả giống hệt nhau).

**Standard** (10 conversation, 101 lượt, 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2446 | 10840 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2484 | 18641 | 1.00 | 5.00 | 368 | 0 |

**Long-Context Stress** (1 conversation, 16 lượt, 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2604 | 21576 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2623 | 8287 | 1.00 | 5.00 | 267 | 8 |

**Công thức và phạm vi đo.**
- *Recall*: chuẩn hóa NFC + `casefold` cả hai phía; đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0, expected rỗng = 0; lấy trung bình theo câu recall.
- *Quality* (0–5) = `4 × (số chuỗi kỳ vọng xuất hiện / tổng chuỗi kỳ vọng) + 1` nếu có ít nhất một chuỗi đúng và câu trả lời ≤ 300 ký tự; rỗng = 0. Đây chỉ là so khớp chuỗi, không phải đánh giá ngữ nghĩa.
- *Agent tokens only*: tổng ước lượng tin user + tin assistant của mọi lượt, gồm cả thread training và thread recall. *Prompt tokens processed*: tổng context mỗi lượt (Baseline: toàn bộ lịch sử thread; Advanced: `User.md` + summary + tin gần nhất, tin hiện tại một lần). *Compactions*: tổng trên mọi thread. *Memory growth*: tổng kích thước `User.md` của các user trong suite sau trừ trước.
- Mỗi câu recall hỏi trong một thread mới; `expected_contains` chỉ dùng ở hàm chấm. Mỗi suite tạo thư mục state tạm mới (`tempfile.TemporaryDirectory`) và agent mới, nên hai lần chạy cho kết quả như nhau.

## Phân tích và test CP5

**Recall qua instance mới.** Advanced đạt 1.00 vì fact nằm trong `User.md` trên đĩa; thread mới và instance mới đọc lại file. Baseline đạt 0.00 vì mọi câu recall chạy ở thread chưa có lịch sử.

**Vì sao Advanced tốn token hơn ở hội thoại ngắn.** Ở Standard, Advanced dùng 18641 prompt token so với 10840 của Baseline, và không compact lần nào. Mỗi lượt Advanced phải mang theo cả `User.md`, còn thread Standard đủ ngắn nên Baseline không phải xử lý lịch sử dài. Đây là chi phí thật của persistent memory.

**Compact ở thread dài.** Ở Stress, Advanced dùng 8287 prompt token so với 21576 của Baseline (ít hơn khoảng 62%) nhờ 8 lần compact: Baseline phải xử lý lại toàn bộ lịch sử ở mỗi lượt, còn prompt của Advanced bị chặn bởi `keep_messages` cộng một summary ngắn.

**Memory growth** là chi phí lưu trữ: 368 byte (Standard) và 267 byte (Stress), tăng theo số field và độ dài giá trị chứ không theo số lượt.

**Rủi ro còn lại.** (1) Summary có thể mất thông tin ngoài các field đã trích: ý chính chỉ giữ 6 mục, mỗi mục 60 ký tự. (2) Trích fact sai sẽ ghi fact sai vào hồ sơ bền vững và lặp lại ở mọi phiên sau. (3) Recall so khớp chuỗi không phát hiện fact cũ sai nằm cạnh fact đúng; vì vậy `answer_from_facts` chỉ nêu giá trị hiện tại và test correction kiểm tra cả giá trị không được xuất hiện.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log `lab/results/pytest-student.txt`, 9 passed):
1. `test_user_markdown_read_write_edit`: tạo hồ sơ, correction thay đúng một dòng (không còn "Đà Nẵng"), câu hỏi và nhiễu không đổi file, `edit_text` chỉ thay lần đầu (`"Huế và Huế"` → `"Đà Lạt và Huế"`) và trả `False` khi không thấy, user khác đọc ra rỗng, `../../ngoai` bị `ValueError`.
2. `test_compact_trigger`: sau 12 tin dài, có compact, còn đúng 2 message và tin gần nhất còn nguyên văn, summary vẫn có "Ngọc An", thread khác có 0 compaction.
3. `test_cross_session_recall`: instance mới + thread mới nhớ tên, nơi ở, nghề, không lẫn user khác; Baseline thì không, nhưng vẫn nhớ trong cùng thread và không tạo file.
4. `test_compact_reduces_prompt_load_on_long_thread`: thread 30 tin dài Advanced < Baseline; đối chứng thread ngắn Advanced > Baseline.
Ngoài ra có test tham số hóa `test_extraction_outside_dataset` với 5 ca ngoài dataset (đổi nơi ở, đi công tác, câu hỏi, đính chính nghề, địa danh bị phủ định đứng sau).

**Kiểm tra test bắt được lỗi (đột biến mã).** Tôi cố ý phá code rồi chạy test cá nhân: (a) bỏ kiểm tra phủ định, (b) compact không giữ fact, (c) Advanced không tính `User.md` vào prompt, (d) `edit_text` thay mọi lần xuất hiện. Lần đầu (a) và (d) vẫn pass, nghĩa là test chưa đủ mạnh. Tôi thêm ca `"Giờ mình ở Huế chứ không còn ở Đà Nẵng."` và ca `"Huế và Huế"`; sau đó cả bốn đột biến đều làm test fail, còn code gốc pass 9/9.

**Một lỗi đã tìm và sửa.** `find_known_locations` chuẩn hóa chuỗi (cắt khoảng trắng đầu) nên vị trí trả về lệch 1 so với mệnh đề gốc, làm "…, giờ mình chuyển sang sống ở Huế." không trích được nơi ở. Sửa bằng cách chuẩn hóa từng mệnh đề trước khi tìm; kiểm lại bằng ca đính chính trong test CP1 và test cá nhân.

## Bonus và tự đánh giá

Không thực hiện bonus (không dùng live mode, không làm entity extraction/confidence threshold). Nhánh live (`_maybe_build_langchain_agent`) chưa triển khai.

**Tự chấm bắt buộc** (thang `docs/RUBRIC.md`; chỉ ghi điểm khi có bằng chứng, không suy từ số test pass):

| Mã | Tiêu chí | Tối đa | Tự chấm | Bằng chứng tôi dẫn | Phần còn thiếu / lý do trừ |
|---|---|---:|---:|---|---|
| C1 | Estimator dùng chung, ổn định | 5 | 5 | `estimate_tokens` trong `memory_store.py`; test `cp1` estimator | Không có; estimator `ceil(len/4)` dùng chung cho Baseline, Advanced và benchmark. |
| C2 | CRUD hồ sơ và đường dẫn user | 10 | 10 | `UserProfileStore`; test CRUD/isolation/path; test cá nhân #1 | Không có; `edit_text` thay một lần, ID không an toàn bị `ValueError`, hai user có file riêng. |
| C3 | Compact có tác dụng | 15 | 15 | `CompactMemoryManager`, `summarize_messages`; test trigger/recent; test cá nhân #2, #4 | Không có; compact giữ đúng recent, summary kế thừa fact cũ, counter theo thread, prompt Stress 8287 so với 21576. Hạn chế: summary chỉ giữ 6 ý chính, mỗi ý 60 ký tự. |
| C4 | Baseline và counter | 10 | 10 | `agent_baseline.py`; test `cp2` | Không có; Baseline nhớ cùng thread, quên thread mới, không tạo `User.md`. |
| C5 | Persistent recall | 15 | 15 | `agent_advanced.py`; test `cp3`; test cá nhân #3 | Không có; đọc lại `User.md` sau instance mới, prompt gồm profile + summary + recent. Hạn chế: trích fact bằng regex. |
| C6 | Correction, nhiễu, tách user | 10 | 10 | `extract_profile_updates`, `_update_profile`; test correction/isolation; ca ngoài dataset | Không có; test correction, nhiễu, câu hỏi và tách user đều pass, kèm 5 ca ngoài dataset. Hạn chế: từ điển chức danh/địa danh hữu hạn. |
| C7 | Định nghĩa chỉ số | 10 | 10 | `recall_points`, `heuristic_quality`, `format_rows`; mục "Hai bảng benchmark" | Không có; recall 0/0.5/1, quality 0–5, đủ 6 cột. Hạn chế: quality chỉ là so khớp chuỗi (đã ghi trong báo cáo). |
| C8 | Giao thức benchmark | 10 | 10 | `run_agent_benchmark`, `_run_suite`; test spy; hai lần chạy giống nhau | Không có; mỗi recall một thread mới, state tạm mới mỗi suite, hai lần chạy giống nhau. |
| C9 | Test cá nhân | 5 | 5 | `lab/tests/student/test_agents.py`; `pytest-student.txt`; kiểm tra đột biến | Không có; 4 test cốt lõi có assertion thật, kiểm tra đột biến bắt được cả 4 lỗi cố ý. |
| C10 | Báo cáo và bằng chứng | 10 | 10 | báo cáo này; `lab/results/` | Không có; hai bảng, trade-off, memory growth, giới hạn, khai AI. |
| | **Tổng bắt buộc** | **100** | **100/100** | | |

**Tự chấm bonus** (ghi riêng, không cộng vào 100): B1 confidence threshold 0/3 · B2 memory decay 0/3 · B3 live mode 0/4 · **Tổng bonus 0/10** (không thực hiện bonus).

**Nhận xét tự đánh giá** (2–4 câu: phần mạnh nhất, phần yếu nhất, nếu có thêm thời gian sẽ làm gì): Phần mạnh nhất: bốn lớp kiểm chứng (autograder, test cá nhân, kiểm tra đột biến, benchmark lặp lại) cùng quyết định đọc lại `User.md` mỗi lượt thay vì giữ fact trong RAM. Phần yếu nhất: bộ trích fact dựa trên regex và từ điển, được viết theo dataset nên recall 1.00 chưa chứng minh tổng quát; chưa làm live mode và bonus. Nếu có thêm thời gian: thêm confidence threshold và test trên nhiều cách diễn đạt hơn.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (Claude Sonnet) hỗ trợ viết và giải thích code CP1–CP5, viết test và bản nháp báo cáo này. Tôi chạy và đối chiếu toàn bộ lệnh ở trên; số liệu trong báo cáo lấy từ log trong `lab/results/`.
- **Tài liệu**: `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, dataset trong `lab/raw-data/`.
- **Giới hạn mô phỏng offline**: token là ước lượng (`len/4`), không phải hóa đơn API; bộ trích fact là regex và từ điển (chức danh tiếng Anh kết thúc bằng engineer/developer/manager…, địa danh/đồ uống/món ăn theo danh sách), được viết dựa trên chính dataset nên recall 1.00 chưa chứng minh tổng quát; agent không phải LLM nên chất lượng câu trả lời chỉ là câu liệt kê fact.
- **Quyết định tự giải thích được**: không giữ fact trong RAM mà đọc lại `User.md` mỗi lượt; trả lời chỉ giá trị hiện tại để không "làm đẹp" recall bằng cách liệt kê cả giá trị cũ; cộng dồn style/interests nhưng thay thế các field đơn trị.
