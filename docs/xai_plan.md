# M5 - Kế hoạch XAI với LIME

## 1. Trạng thái
Bản thiết kế Week 1.
Chưa chạy LIME trên dataset hoặc test.
Đây là phần tùy chọn, chỉ thực hiện khi core đúng tiến độ.

## 2. Mục tiêu
Dùng LIME để hỗ trợ diễn giải dự đoán của PhoBERT
trên từng review cụ thể.

Câu hỏi phân tích:
- Những từ/cụm từ nào có trọng số hỗ trợ hoặc phản đối
  lớp đang được giải thích trong mô hình xấp xỉ của LIME?
- Kết quả này gợi ý điều gì về các case phân loại sai?
- Giải thích có ổn định khi thay đổi seed hay không?

## 3. Điều kiện thực hiện
- Ba model core đã có dev result theo kế hoạch.
- Checkpoint/config PhoBERT đã khóa.
- Test evaluation và pipeline error analysis đã ổn.
- Nhóm xác nhận mở phần XAI theo gate của dự án.
- Nếu core chậm, hoãn hoặc bỏ LIME.

## 4. Chọn case
Dự kiến khoảng 20-30 review đại diện.

Ưu tiên:
- Case nhầm SPAM-1 và NO-SPAM.
- Case nhầm SPAM-2 và SPAM-3.
- Case thuộc các nhóm trong error taxonomy.
- Một số case dự đoán đúng để đối chiếu.
- Bao phủ các lớp trong phạm vi dữ liệu cho phép.

Ghi ID và lý do chọn từng case trước khi xem kết quả LIME.
Không chỉ chọn những giải thích trông hợp lý hoặc đẹp.

## 5. Đầu vào cần từ M3
- Checkpoint và tokenizer PhoBERT đã khóa.
- Hàm nhận danh sách review, trả xác suất bốn lớp.
- Thứ tự cột xác suất: 0, 1, 2, 3.
- Preprocessing giống hệt pipeline inference chính thức.
- Có thể truy về config, dataset version và run ID.

Không tự viết preprocessing khác để chạy LIME.

## 6. Quy trình dự kiến ở Week 3
1. Nhận danh sách case và prediction đã chốt.
2. Kiểm tra wrapper trả xác suất đúng thứ tự lớp.
3. Cố định và ghi seed, số mẫu perturbation, số đặc trưng.
4. Giải thích lớp PhoBERT dự đoán cho từng review.
5. Với case sai, cân nhắc giải thích thêm lớp thật để đối chiếu.
6. Lưu kết quả cùng ID review và cấu hình LIME.
7. Kiểm tra độ ổn định trên một số case với các seed khác.
8. Viết nhận xét và giới hạn; không dùng kết quả để tuning test.

## 7. Đầu ra dự kiến
- Danh sách case và lý do lựa chọn.
- Review, nhãn thật, nhãn dự đoán và xác suất.
- Bảng trọng số đặc trưng hoặc hình highlight từ LIME.
- Nhận xét ngắn gắn với từng case.
- Cấu hình chạy và ghi chú về độ ổn định.

## 8. Giới hạn diễn giải
- LIME là local model interpretation, không phải causal explanation.
- Giải thích một review không đại diện cho toàn bộ model.
- Trọng số thuộc mô hình xấp xỉ cục bộ của LIME.
- Kết quả có thể nhạy với seed, cách chia từ và số mẫu.
- Biến thể do LIME tạo có thể không tự nhiên hoặc đổi nghĩa.
- Không mặc định các biến thể LIME giữ nguyên nhãn.
- Quy tắc giữ nghĩa/nhãn của robustness không được áp dụng
  như một giả định cho các mẫu perturbation nội bộ của LIME.