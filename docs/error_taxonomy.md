# M5 - Phân tích lỗi mô hình

## Mục tiêu
Phân tích các trường hợp dự đoán sai của TF-IDF + LR,
BiLSTM và PhoBERT trong bài toán phân loại review 4 lớp.

## Nhãn bài toán
- 0: NO-SPAM
- 1: SPAM-1 (fake)
- 2: SPAM-2 (brand)
- 3: SPAM-3 (irrelevant)

## Nhóm ngôn ngữ cần ghi nhận
| Tag | Mô tả |
| --- | --- |
| generic_positive | Khen chung chung, thiếu chi tiết |
| brand_shop_only | Chỉ nói về shop hoặc thương hiệu |
| irrelevant_text | Nội dung không liên quan |
| mixed_content | Pha trộn trải nghiệm sản phẩm với nội dung khác |
| noisy_text | Teencode, lặp ký tự hoặc lỗi gõ |

## Cặp nhầm cần chú ý
- SPAM-1 và NO-SPAM: 1->0 hoặc 0->1.
- SPAM-2 và SPAM-3: 2->3 hoặc 3->2.
- Vẫn ghi nhận các cặp nhầm khác.

## Nguyên tắc
- Các tag mô tả ngôn ngữ, không thay thế nhãn thật.
- Một review có thể có nhiều tag.
- Không coi mọi lời khen là spam.
- Không tự sửa nhãn dữ liệu.
- Chỉ phân tích lỗi khi có prediction thật.
- Phân tích test sau khi model/config đã khóa.
- Phân biệt quan sát với giả thuyết giải thích lỗi.