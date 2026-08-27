# M5 - Robustness Protocol

## 1. Trạng thái
Bản thiết kế Week 1, chờ nhóm thống nhất.
Chưa chạy robustness trên test.

## 2. Mục tiêu
Đánh giá mức thay đổi hiệu năng khi review có nhiễu nhẹ,
nhưng vẫn giữ được ý nghĩa và nhãn của review gốc.

## 3. Ba loại noise ưu tiên

### Repeated characters
- Lặp thêm 1-2 lần ký tự cuối của một từ được phép.
- Mỗi review chỉ thay đổi một vị trí.
- Ví dụ minh họa: "đẹp" -> "đẹppp".
- Không sửa URL, số, mã sản phẩm hoặc tên thương hiệu.

### Teencode / abbreviation
- Dùng danh sách thay thế được nhóm duyệt trước.
- Chỉ thay cả từ, không thay chuỗi con trong từ khác.
- Mỗi review tối đa một phép thay thế.
- Ví dụ ứng viên: "không" -> "ko".
- Phải kiểm tra ngữ cảnh; bỏ qua trường hợp gây mơ hồ.

### Emoji / punctuation
- Bắt đầu bằng lặp một dấu chấm than cuối câu.
- Chỉ thao tác trên emoji đã có nếu nhóm duyệt rule cụ thể.
- Không tự thêm emoji tích cực, tiêu cực hoặc mỉa mai.
- Không xóa dấu câu có thể làm thay đổi cách hiểu.

## 4. Phần mở rộng
Chỉ cân nhắc ở Week 3 nếu core đúng tiến độ:
- Light typo.
- Whitespace / casing.

## 5. Quy tắc thử nghiệm
- Week 1 chỉ kiểm tra bằng câu tự viết và review train.
- Chạy từng loại noise riêng, chưa trộn nhiều noise.
- Cố định seed và ghi phiên bản rule.
- Không ghi đè dữ liệu gốc.
- Nếu không có vị trí hợp lệ, giữ nguyên và đánh dấu skipped.
- Lưu ID, text gốc, text biến đổi, noise và vị trí thay đổi.

## 6. Kiểm tra giữ nguyên nghĩa và nhãn
- Người đọc đối chiếu review gốc và review biến đổi.
- Đánh dấu accepted, rejected hoặc uncertain.
- Chỉ accepted mới được dùng để đánh giá robustness.
- Không dùng prediction của model để quyết định giữ nhãn.
- Ghi số mẫu bị loại/bỏ qua để tránh che giấu thiên lệch.

## 7. Đánh giá dự kiến ở Week 3
- Chỉ chạy khi nhóm thông qua gate và model/config đã khóa.
- Dùng cùng các cặp review gốc/biến đổi cho ba model.
- So sánh Macro-F1 và per-class F1.
- So clean/noisy trên đúng cùng tập ID được chấp nhận.
- Báo số mẫu, phân bố lớp và tỷ lệ biến đổi thành công.
- Không dùng kết quả test noisy để tuning.