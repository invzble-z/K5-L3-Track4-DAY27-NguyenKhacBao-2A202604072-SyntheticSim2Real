# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202604072
- **Họ và tên:** Nguyễn Khắc Bào
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa trên tập kiểm định sẽ **tăng giả tạo** (bị thổi phồng đáng kể) so với khi chia theo cảnh, nhưng đây là kết quả ảo do rò rỉ dữ liệu (data leakage) chứ không phản ánh năng lực thực tế của mô hình. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | **Lệch phân phối (domain shift) và học đặc trưng giả:** dữ liệu AI sinh thường chứa lỗi vật lý (ánh sáng phản chiếu sai, hạt mưa không tự nhiên, kết cấu bề mặt giả), mô hình sẽ học các dấu vết nhân tạo này thay vì đặc trưng thật. **Suy giảm hiệu năng thực tế:** khi tỷ lệ ảnh AI chưa lọc lớn, hiệu năng trên tập kiểm định thật thường tụt giảm thay vì tăng. Bắt buộc phải lọc chất lượng, kiểm tra lại nhãn và khống chế tỷ lệ trộn (thường thử nghiệm từ 10–30 %). |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | **Không.** Lượng thông tin độc lập vẫn chỉ là 24 khung hình, không hề tăng độ đa dạng về bối cảnh, góc camera, khoảng cách hay mật độ vật thể. Lặp nguyên bản (naive oversampling) chỉ tương đương việc tăng trọng số loss cho 24 khung đó lên 15 lần, khiến mô hình overfit nặng vào đúng nền đường và ánh đèn của 24 khung này mà không tổng quát hóa được sang cảnh đêm mưa mới. Nếu buộc phải lặp, cần đi kèm data augmentation đa dạng (cắt ghép, đổi màu/sáng, che khuất) nhưng vẫn không thể thay thế dữ liệu từ cảnh mới. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | **Nhiễu khớp thống kê log thật tốt hơn** cho độ chính xác trong môi trường triển khai (in-distribution): nó mô phỏng đúng đặc tính cảm biến, độ mờ, độ chói và phân phối mưa thực tế từ log, giúp mô hình không bị phân tán dung lượng vào các nhiễu phi thực tế. Nhiễu thật rộng chỉ tốt hơn cho khả năng chống chịu ngoài phân phối (OOD robustness) khi môi trường vận hành thay đổi mạnh (camera khác, thời tiết cực đoan chưa từng có trong log). |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Khi dồn 85 % cho dữ liệu tổng hợp và chỉ còn 15 % cho nhóm cũ, cần theo dõi trên tập kiểm định thật của riêng nhóm cũ (so với baseline): (1) **Recall / F1 theo lát cắt của nhóm cũ** (`day_clear`) — chỉ số trực diện nhất, tụt quá ngưỡng cho phép nghĩa là đang quên; (2) **FPR trên nhóm cũ** — thường tăng vọt khi `α` quá cao vì ngưỡng quyết định bị kéo lệch về nhóm được ưu tiên (Precision ban ngày sập); (3) **Backward Transfer / Forgetting Measure** — `BWT < 0` khẳng định hiệu năng nhóm cũ đã suy giảm sau khi cập nhật. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **0,972**, đêm mưa `night_rain` = **0,467**, `macro_recall` = **0,839**.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **0,909**, độ thổi phồng `optimism_gap` = **+0,442**.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Điểm `overall` là trung bình theo số mẫu, mà `day_clear` chiếm 360/612 khung kiểm định nên recall tổng vẫn đạt 0,869 dù đêm mưa chỉ 0,467 (Precision 0,596, F1 0,523); chỉ khi tách theo lát cắt (`macro_recall` 0,839 và cột `night_rain` trên biểu đồ) mới thấy sự cố. Bản chia theo khung còn tệ hơn: `check_scene_leakage` cho thấy **216 cảnh dùng chung, 432/432 khung kiểm định (100 %) thuộc cảnh đã có trong tập train**. Ở đêm mưa, tập train thật chỉ có 2 cảnh (12 khung), nên khi các khung cùng cảnh (cùng nền đường, ánh đèn, kênh nền `scene_bg`) nằm ở cả hai phía, mô hình chỉ cần "nhớ cảnh" là đoán đúng → recall đêm mưa nhảy từ 0,467 lên 0,909 (overall 0,958) mà năng lực tổng quát sang cảnh mới không hề tăng. Ca càng hiếm thì càng ít cảnh, mỗi cảnh chiếm tỷ trọng lớn, nên độ thổi phồng ở ca hiếm (+0,44) lớn hơn hẳn ở ban ngày (0,972 → 0,972).

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 mẫu | Toàn bộ là cảnh đêm mưa AI sinh có điều kiện; chưa kiểm chứng nhãn. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 216 (72 thiếu vật + 72 lệch hộp + 72 vật ma), còn 424 (giữ 66,25 %) | Precision mẫu sạch trên tập kiểm tay = **1,000** (45 mẫu được giữ trong 60 mẫu kiểm tay, tỷ lệ loại đúng mẫu bẩn = 1,000, nhiễu còn sót = 0 %). Thứ tự ưu tiên loại trừ bảo đảm 424 + 72 + 72 + 72 = 640. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 105 (26 rò rỉ sang tập kiểm định + 79 gần trùng), còn **319** | 26 mẫu có cosine ≥ 0,95 với khung kiểm định thật: nếu giữ lại, điểm kiểm định sẽ bị thổi phồng giống lỗi ở CP1. 79 mẫu gần trùng chỉ nhân trọng số của cùng một nội dung mà không thêm thông tin. Ngân sách 140 mẫu bất định nhất được chọn từ 319 mẫu này (`after_informative_budget` = 140). |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | ESS = **215,3** | So với số lượt danh nghĩa = **852** (504 + 96 + 72 khung thường + 12 khung đêm mưa × 15). ESS chỉ bằng ~25 % số lượt danh nghĩa (lấy mẫu mới độc lập cùng số lượng cho ESS = 852): nhân bản làm phương sai trọng số tăng nên lượng thông tin bị trần, không phải 180 mẫu mới. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0,157**, khoảng cách chuẩn L2 `mean_l2_gap` = **7,753**. (Trước đó `sanitize_sim_pool` loại 13/420 khung sim lỗi render: 9 khung NaN/Inf và 4 khung gai |x| > 20, còn 407.)
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):

  | Cấu hình (sim chiếm 30 % ngân sách) | Recall `night_rain` | Recall `day_clear` | F1 `day_clear` | `macro_recall` |
  |---|---|---|---|---|
  | `real_only` | 0,467 | 0,972 | 0,983 | 0,839 |
  | `raw_sim` | 0,617 | 0,483 | **0,582** | 0,750 |
  | `wide_dr` (dropout 78 %, jitter 3,4) | 0,683 | 0,956 | 0,966 | 0,864 |
  | `targeted_dr` | **0,967** | 0,967 | 0,961 | **0,953** |

  `raw_sim` thất bại vì đặc trưng sim bị phóng đại thang đo và lệch tâm (khoảng cách trung bình L2 = 7,75) và không có hiện tượng rớt tín hiệu: head học ranh giới theo thang đo của sim, kéo lệch bias nên đêm mưa chỉ nhích lên 0,617 trong khi ban ngày sập (recall 0,483, F1 0,582). `wide_dr` khắc phục được phần ban ngày (do nhiễu lớn làm mẫu sim kém "nổi bật" nên ít kéo lệch ranh giới), nhưng rớt 78 % phần tử và nhiễu ±340 % phá huỷ chính các kênh mưa mang tín hiệu nhãn, nên đêm mưa chỉ đạt 0,683. `targeted_dr` chuẩn hoá theo kênh rồi đưa về đúng mean/std của các phần tử còn hoạt động trong log thật, sau đó áp dropout đúng 15,7 % → phân phối sim khớp log thật, đêm mưa tăng +0,50 (0,467 → 0,967) mà F1 ban ngày chỉ giảm 0,022.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,20**; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): **0,45; 0,65; 0,85** (F1 ban ngày lần lượt 0,942; 0,926; 0,854 < mức tối thiểu 0,943). α = 0,20 và 0,30 cùng cho recall đêm mưa 0,967, quy tắc hoà chọn α nhỏ hơn; F1 ban ngày tại α* = 0,964, precision ban ngày trong `candidate_v2.json` = 0,961.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,50** (FPR ban ngày = **0,039**), sai số hiệu chuẩn `ECE` = **0,041**.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **0,467**, F1 ban ngày = **0,983**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **0,617**, F1 ban ngày = **0,793**.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = **0,967** (F1 đêm mưa 0,983), F1 ban ngày = **0,964**.
  - Đối chứng thêm: lặp lại khung đêm mưa thật ×15 cùng ngân sách cho đêm mưa 0,850, F1 ban ngày 0,980, vẫn kém `det-v2` 0,117 recall đêm mưa.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập "test" này gồm 240 mẫu tổng hợp (lấy từ chính kho dữ liệu đã đưa vào train) + 60 mẫu thật, nên đo mức mô hình khớp với phân phối dữ liệu sinh chứ không phải dữ liệu thật. Đường này tăng đơn điệu theo α (0,541 → 0,904 → 0,962 → 0,968 → 0,975 ở α = 0,65) và luôn "khuyên" đẩy α lên cao, trong khi trên tập thật F1 ban ngày đã tụt dưới ngưỡng bảo vệ từ α = 0,45 (0,942) và còn 0,854 ở α = 0,85. Dùng nó làm thước đo phát hành sẽ chọn α ≈ 0,65 và phát hành một mô hình báo động giả nhiều vào ban ngày; quyết định chỉ được đo trên dữ liệu thật, chia theo cảnh và chưa từng dùng để sinh dữ liệu.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - **B1** – `starter/audit.py::optimism_gap`: trả về `honest − leaky` (đảo dấu). Hậu quả: độ thổi phồng +0,44 hiện thành −0,44, báo cáo sẽ kết luận bản chia theo khung "bi quan hơn" và che mất lỗi rò rỉ cảnh. Sửa: `leaky − honest`.
  - **B2** – `starter/label_trust.py::box_area`: nhân thẳng `(x2−x1)(y2−y1)`, nên hộp ngược (x2 < x1, y2 < y1) như hộp giao của hai hộp rời nhau cho diện tích **dương**. Hậu quả: IoU của hai hộp không chồng nhau ≠ 0, hộp verifier rỗng/ngược không bị coi là "thiếu vật" → mẫu ảo giác lọt qua cổng Label Trust. Sửa: chặn chiều rộng và chiều cao về ≥ 0.
  - **B3** – `starter/sim_adapt.py::channel_mean_std`: tính một mean/std chung cho cả ma trận rồi lặp ra mọi kênh. Hậu quả: không chuẩn hoá được từng kênh có thang đo khác nhau (sim phóng đại 3–4 lần ở một số kênh), Targeted DR không khớp được phân phối thật, khoảng cách L2 bị ước lượng sai. Sửa: `X.mean(axis=0)`, `X.std(axis=0)` (chặn dưới 1e-6).
  - **B4** – `starter/mixing.py::expected_calibration_error`: lấy trung bình đều sai số của các bin. Hậu quả: một bin chỉ có 1 mẫu nhưng sai lớn có trọng số ngang bin 9 mẫu (ví dụ trong test: 9 mẫu p = 0,85 và 1 mẫu p = 0,05 đều có nhãn 1, bản lỗi cho 0,55 thay vì 0,23), ECE bị thổi phồng/thất thường, dẫn tới so sánh hiệu chuẩn sai. Sửa: trọng số `n_b / N`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Đúng.** Recall đêm mưa tăng giả tạo từ 0,467 (chia theo cảnh) lên 0,909 (chia theo khung), `optimism_gap` = +0,442, do 100 % khung kiểm định của bản chia sai thuộc cảnh đã có trong train.
  2. **Đúng về hướng, lệch một phần về độ lớn.** Trộn bừa ở α = 0,30 làm F1 ban ngày sập từ 0,983 xuống 0,793 như dự đoán, nhưng recall đêm mưa không giảm mà vẫn nhích lên 0,617 (so với 0,467), vì trong 640 mẫu vẫn có khoảng 2/3 mẫu sạch mang tín hiệu mưa đúng. Tuy vậy mức tăng kém xa bản đã lọc (0,967). Cơ chế chính trên dữ liệu này là nhãn ảo giác (thiếu vật, lệch hộp, vật ma) và sim chưa căn chỉnh thang đo kéo lệch ranh giới quyết định, hơn là "dấu vết render" như dự đoán ban đầu.
  3. **Đúng.** Với dữ liệu MSHV của tôi, tập train có 12 khung đêm mưa (không phải 24); nhân ×15 cho 852 lượt danh nghĩa nhưng ESS chỉ 215,3 (~25 %). Điểm lệch: cùng ngân sách, oversample vẫn đẩy recall đêm mưa lên 0,850 (cao hơn tôi nghĩ), nhưng vẫn thua dữ liệu tổng hợp đã lọc + Targeted DR (0,967) vì không thêm cảnh mới.
  4. **Đúng.** Nhiễu khớp thống kê log thật (`targeted_dr`) đạt recall đêm mưa 0,967 so với 0,683 của nhiễu thật rộng (`wide_dr`), với F1 ban ngày gần như nhau (0,961 so với 0,966). Lập luận về OOD robustness chưa kiểm chứng được trong lab này vì không có tập ngoài phân phối.
  5. **Đúng.** Ở α = 0,85, F1 ban ngày tụt 0,983 → 0,854 và recall ban ngày 0,972 → 0,844; ở α = 0,45 recall ban ngày vẫn 0,950 nhưng F1 đã 0,942 (dưới ngưỡng 0,943) — tức F1/precision ban ngày (tương ứng FPR tăng) cảnh báo sớm hơn recall. Chỉ số BWT không được đo trong lab này.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: (1) Tập kiểm định thật hiện tại đã được dùng hai lần (chọn α* và chọn ngưỡng) nên con số 0,967 có phần lạc quan → cần một **tập đêm mưa thật mới, khác cảnh, thu sau ngày tạo dữ liệu**, chia theo `scene_id`, để đo lại F1 đêm mưa và F1/FPR ban ngày với ngưỡng cố định 0,50. (2) **Phát lại nhật ký (log replay) và kiểm thử vòng kín** trên các đoạn đêm mưa và ban ngày, đo tỷ lệ phanh/né giả và bỏ sót người đi bộ ở mức hệ thống, không chỉ ở mức khung. (3) **Cổng phát hành theo lát cắt**: chặn phát hành nếu F1 `day_clear` tụt > 2 % so với `det-v1`, FPR ban ngày > 5 % hoặc ECE > 0,06; theo dõi cả `day_occluded` và `night_clear` (hiện 0,943 và 0,918 F1, thấp hơn `v1`). (4) Chạy **shadow mode** song song `det-v1` và giám sát trôi dữ liệu (`dropout_p`, khoảng cách đặc trưng so với log mưa) để biết khi nào cần ước lượng lại Targeted DR.
