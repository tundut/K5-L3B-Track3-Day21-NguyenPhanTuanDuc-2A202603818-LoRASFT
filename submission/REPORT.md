# LAB 21 · Báo cáo (1 trang)

Nhóm: Nguyễn Phan Tuấn Đức (MSSV: 2A202603818 · Lớp: L3B) · Máy: Colab Tesla T4 (15 GB VRAM, fp16) · Adapter: live do nhóm train (`adapters/n21-lora`)
Đường: LogiX · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-NguyenPhanTuanDuc-2A202603818-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1PviJ2axyUsrAprn770g5-hbRD8H9UyCR?usp=sharing · Công cụ AI đã dùng: Antigravity (hỗ trợ chạy pipeline, chẩn đoán lỗi CUDA `llama-server` và tổng hợp báo cáo; mọi số liệu đều trích trực tiếp từ `results/*.json`)

## 1 · Mask audit
Ở mode mặc định `decision` (`--mask last`), trên mẫu kiểm tra `A-0002` (decision 3/4), chỉ có **37 / 1194 token (3.1%)** được tính loss — đúng duy nhất quyết định cuối `<tool_call>…</tool_call><|im_end|>` (trên toàn bộ tập train: **34,400 / 1,118,648 token**, chiếm **3.08%**). Toàn bộ system prompt, câu hỏi người dùng, các lượt gọi tool trước đó, khối `<tool_response>` và thẻ `<think></think>` đều được gán nhãn `-100` để loại khỏi loss. Tool result tuyệt đối không được tính loss vì đó là dữ liệu do môi trường/database trả về chứ không phải phát ngôn của model; ngược lại, mode `everything` tính loss trên cả 1194/1194 token (`tool results supervised = True`) sẽ làm pha loãng gradient và khiến model học bịa observation. Ngoài ra, tách mỗi quyết định thành một dòng đảm bảo prompt lúc inference luôn là prefix khớp 100% với chuỗi training (`prompt_alignment_ok = True`), thay vì chỉ `1/4` lượt khớp khi render cả trajectory.

## 2 · Train
Config: LoRA `r = 16`, `α = 32`, `dropout = 0.05`, `target_modules = all-linear` (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, 10.09M / 606.14M tham số trainable = 1.67%), `lr = 2e-4`, `epochs = 1`, `effective_batch = 8`, `max_length = 1536`, `warmup_steps = 10`, `seed = 21`, `fp16` · rows: **1,040** dòng quyết định (lọc từ 1,058 trajectory → 782 sau verdict filter → 727 sau khử trùng, tách nghiêm ngặt theo `task_id` để 0 task dev lọt vào train) · thời gian: **10.8 phút** (`647.9s`, 130 bước).
Training loss giảm nhanh từ `0.6457` (step 5) xuống `0.0040` (step 130), cho thấy adapter khớp rất sát phân phối quyết định trên tập train. Tuy nhiên không thể dùng training loss để kết luận chất lượng mô hình vì loss thấp chỉ đo cross-entropy từng token trên dữ liệu đã thấy (có thể overfit hoặc hỏng contract khác), nên phải chọn và đánh giá mô hình bằng điểm end-to-end `pass^k` trên tập dev held-out.

## 3 · Base vs adapted trên cùng dev task IDs (`n = 60` task/contract, `k = 3`, `temperature = 0.7`, tất cả run `live`)

| | prompt | pass^1 | pass^k | format | tokens / solved |
|---|---|---|---|---|---|
| base (zero-shot, tham chiếu) | zero | 0.11 | 0.07 | 1.00 | 15,714 |
| base (prompt tốt nhất) | few | 0.28 | **0.25** | 1.00 | 14,207 |
| adapted (`adapters/n21-lora`) | zero | 0.97 | **0.95** | 1.00 | 3,463 |
| regression: `sql` (contract không train) | few (base → adapted) | 0.28 → 0.36 | 0.17 → 0.32 (`+0.15`) | 0.67 → 0.99 | 1,816 → 1,418 |

Kết luận: LoRA SFT thắng vượt trội baseline prompt mạnh nhất (`base-tool-few`) trên contract được train (`tool`): `pass^k` tăng từ **0.25 → 0.95** (`+0.70`, `pass^1` từ `0.28 → 0.97`), đồng thời bỏ được few-shot prompt nên giảm prompt trung bình từ `1,917` xuống `1,055` token/call và giảm mạnh chi phí từ **14,207 → 3,463 tokens/solved** (giảm ~75.6%). Đổi lại, ta tốn chi phí thu thập/lọc dữ liệu expert (1,040 dòng), ~10.8 phút train và cần kiểm soát rủi ro lệch phân phối; rất tích cực là trên contract không được train (`sql`), adapter **không gây regression** mà còn tăng `pass^k` từ `0.1667` (`0.17`) lên `0.3167` (`0.32`, delta `+0.15`) nhờ tỉ lệ sinh đúng định dạng SQL tăng mạnh từ `0.67` lên `0.99`.

## 4 · Export (merge → GGUF f16 → Q8_0 / Q4_K_M, chấm lại trên cùng 30 dev task đầu, `k = 3`, `live`)

| file | MB | pass^1 | pass^k | format | tokens / solved |
|---|---|---|---|---|---|
| trước export (HF, cùng 30 task) | — | 0.97 | 0.93 | 1.00 | 3,463 |
| `n21-f16.gguf` | 1198.2 | 0.99 | 0.97 | 1.00 | 2,991 |
| `n21-Q8_0.gguf` | 639.4 | 0.99 | 0.97 | 1.00 | 2,991 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.91 | 0.87 | 1.00 | 3,025 |

Chat template nằm đầy đủ trong file GGUF (`template_in_gguf = true`, `4,168` ký tự, `same_task_ids = true`, `template_kwargs_sent = true`), và `format` giữ nguyên `1.00` ở mọi phiên bản. Xuất sang `f16` (`1198.2 MB`) và `Q8_0` (`639.4 MB`, nhỏ hơn ~47%) **không làm mất điểm** so với bản HF trước export (`pass^k = 0.97` vs `0.93`, chênh lệch nằm trong nhiễu sampling ở `temperature = 0.7`); riêng `Q4_K_M` (`396.7 MB`, nhỏ hơn ~3×) dù vẫn giữ `format = 1.00` nhưng bị suy giảm độ chính xác xuống `pass^k = 0.87` (`-0.07` so với HF, `-0.10` so với `f16`/`Q8_0`), cho thấy `Q8_0` là điểm cân bằng tốt nhất cho mô hình nhỏ 0.6B này.

## 5 · Điều chúng tôi chưa chắc
Phép đo còn các giới hạn sau: (1) chỉ huấn luyện với **một seed duy nhất** (`seed = 21`) và một cấu hình hyperparameter (`r = 16, lr = 2e-4, 1 epoch`), chưa kiểm chứng phương sai giữa nhiều seed hay sweep hyperparameter; (2) bước 3 chấm trên `60` task dev mỗi contract với `k = 3`, còn bước 4 export chỉ chạy lại trên lát cắt `--limit 30` task dev đầu tiên (chưa chạy lại regression `sql` trên file GGUF và chưa thử nghiệm bỏ `--no-template-kwargs`); (3) khác biệt nhỏ giữa HF (`fp32` eval trên T4) và `llama-server` (`f16`/`Q8_0` trên CUDA 12) ở `temperature = 0.7` có thể chịu ảnh hưởng của nhiễu ngẫu nhiên và khác biệt triển khai sampling; (4) benchmark LogiX là môi trường giả lập đóng với schema/tool cố định, chưa đánh giá mức độ tổng quát hoá sang các yêu cầu mở hoặc khả năng hội thoại chung ngoài LogiX.
