# Kết quả VietOCR Table

Checkpoint được chọn ở epoch 3 theo CER tên sản phẩm. Run dùng VietOCR VGG19-BN + Seq2Seq bản phát hành v0.3.2, khóa CNN, cập nhật Seq2Seq trên CPU với seed 73, batch 32 và learning rate 2e-04. Cả hai lượt đánh giá dùng cùng bộ **438 trường Validation**. [Nguồn checkpoint khởi tạo](https://github.com/pbcquoc/vietocr/releases/tag/v0.3.2)

Checkpoint SHA-256 là b8d909a946686fb12e256e1fd559878dc24e3ebfb57a172d6cef09dd0ecfea23. [Checkpoint](runs/official_to_table/best.pth) · [Metadata](runs/official_to_table/best_checkpoint.json) · [Log](runs/official_to_table/training_log.jsonl)

## Pretrained chính thức → fine-tune

| Trường hoặc nhóm | Số trường | CER ↓ | WER ↓ | Exact Match ↑ | Numeric Accuracy ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Toàn bộ | 438 | 2,37% → 0,75% | 7,93% → 3,06% | 91,78% → 96,35% | 93,91% → 96,79% |
| STT | 36 | 13,89% → 8,33% | 13,89% → 8,33% | 86,11% → 91,67% | 86,11% → 91,67% |
| Tên hàng hóa/dịch vụ | 66 | 2,68% → 0,36% | 12,02% → 2,19% | 77,27% → 93,94% | — |
| Đơn vị tính | 60 | 0,00% → 0,45% | 0,00% → 1,67% | 100,00% → 98,33% | — |
| Số lượng | 88 | 1,33% → 1,33% | 1,14% → 1,14% | 98,86% → 98,86% | 98,86% → 98,86% |
| Đơn giá | 93 | 2,24% → 0,20% | 6,45% → 1,08% | 93,55% → 98,92% | 93,55% → 98,92% |
| Thành tiền | 95 | 2,35% → 1,41% | 10,53% → 7,37% | 90,53% → 93,68% | 92,63% → 94,74% |
| Tên chưa gặp trong Train | 33 | 2,00% → 0,46% | 7,92% → 2,97% | 84,85% → 90,91% | — |
| Tên nhiều dòng | 10 | 0,00% → 0,00% | 0,00% → 0,00% | 100,00% → 100,00% | — |

Numeric Accuracy toàn bộ tính trên 312 trường số. Các chỉ số cho tên nhiều dòng được đo sau khi ghép dự đoán theo thứ tự dòng.

## Coverage

Có 4162 crop Train và 452 crop Validation. Một trường tên có thể sinh nhiều crop.

| Trường | Trường dùng cho Train | Validation đã chấm / có nhãn | Coverage |
| --- | ---: | ---: | ---: |
| STT | 319 | 36 / 214 | 16,82% |
| Tên hàng hóa/dịch vụ | 671 | 66 / 215 | 30,70% |
| Đơn vị tính | 122 | 60 / 151 | 39,74% |
| Số lượng | 794 | 88 / 196 | 44,90% |
| Đơn giá | 962 | 93 / 184 | 50,54% |
| Thành tiền | 1167 | 95 / 214 | 44,39% |

Trên nhóm tên chưa gặp trong Train, bộ crop phủ 33/115 trường. Exact Match chuyển từ 28/33 thành 30/33. Phần chọn crop dựa trên đối chiếu OCR cũ với nhãn, vì vậy đây là đánh giá recognizer trên phần dữ liệu đã căn được. Mốc 42,61% được báo trước thuộc pipeline trích xuất và có phạm vi đo khác.

QA toàn bộ crop đã kiểm tra hash, khả năng giải mã, kích thước, transcript và phân tách Train–Validation. Kiểm tra trực quan lấy mẫu, thêm 145 trường đã đối chiếu bằng mắt và loại 4 trường có lỗi crop trước khi chạy mô hình. Kiểm tra lỗi sau khi chạy tìm thấy hai crop có dấu gạch đầu mục ngoài tên gốc ở bill_695-005 và bill_695-006. Cả hai lượt đánh giá giữ nguyên bộ crop và nhãn đã chốt. [QA](qa/final/verification.json) · [Quyết định duyệt](review_decisions.json)

## Đối chiếu checkpoint POS được bàn giao

| Nhóm | Số trường | CER | WER | Exact Match | Numeric Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Toàn bộ | 438 | 8,02% | 16,40% | 88,36% | 94,55% |
| Tên hàng hóa/dịch vụ | 66 | 14,64% | 31,69% | 62,12% | — |
| Tên chưa gặp trong Train | 33 | 21,26% | 34,65% | 66,67% | — |

Checkpoint POS chỉ dùng để đối chiếu. Ở bill_695-006, decoder POS lặp ký tự đến giới hạn độ dài. [Metrics POS](runs/pos_eval/baseline_metrics.json)

Kết quả theo trường, theo crop và theo tập con có trong các file JSON. Các file JSONL lưu dự đoán gốc để truy vết. Test gốc dành cho đánh giá hệ thống sau khi tích hợp TATR. [So sánh](runs/official_to_table/comparison.json) · [Baseline](runs/official_to_table/baseline_metrics.json) · [Fine-tune](runs/official_to_table/fine_tuned_metrics.json) · [Tích hợp](README.md)
