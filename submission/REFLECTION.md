# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (trợ lý lập trình AI chạy trong môi trường máy cá nhân).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Đọc tài liệu lab và tóm tắt yêu cầu; cài đặt các hàm trong `starter/` theo docstring và sửa 4 lỗi `B1`–`B4`; thiết kế hàm thử thách mở `build_v2_recipe`; tổng hợp số liệu từ `results/*.json` để soạn mục 2–6 của `REPORT.md`. Năm dự đoán ở mục 1 do tôi tự viết trước khi chạy `python run.py all`. Tôi đã đọc lại toàn bộ mã trong `starter/` và số liệu trong báo cáo để có thể giải thích khi vấn đáp.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - **Kiểm chứng bằng test:** chạy `pytest` (25/25 test công khai đạt), `python run.py check CP1`…`CP5` (đều `ĐẠT`) và `python evaluate.py` (70/70 điểm thử công khai trên fixture P1, P2).
  - **Kiểm chứng `build_v2_recipe` không chỉ khớp dữ liệu mẫu:** điểm preview trên P1/P2 đo ngay trên tập kiểm định đã dùng để chọn α và ngưỡng nên lạc quan. Vì vậy tôi dùng `data/generate.py` sinh thêm 5 gói dữ liệu khắc nghiệt hơn (dropout 0,42; nhiễu nhãn 55 %; sim phóng đại 6 lần, lệch 2,5; ...), mỗi gói kèm một gói cùng phân phối nhưng khác seed làm "tập kiểm tra ẩn" riêng, rồi chấm bằng đúng công thức của `evaluate.py`. Phiên bản đầu (ràng buộc F1 ban ngày cứng, chỉ cho tụt 0,5–1 %) chỉ đạt 29–66 % vì gần như luôn chọn α = 0 và bỏ lỡ cải thiện đêm mưa; phiên bản cuối tối ưu trực tiếp theo thang điểm với biên an toàn 0,015 đạt trung bình ~97 % trên các gói khó. Các gói thử này chỉ nằm ngoài repo, không dùng trong `results/`.
  - **Gợi ý sai của AI đã phát hiện:** trong bản nháp mục 5 của `REPORT.md`, AI ghi rằng ECE bản lỗi `B4` trên ví dụ test là 0,45. Tôi tính lại bằng mã (2 bin có sai số |1 − 0,85| = 0,15 và |1 − 0,05| = 0,95, trung bình đều = 0,55) và thấy con số đúng là 0,55 so với 0,23 của bản có trọng số `n_b / N`, nên đã sửa lại trong báo cáo.
