# Fine-tune VietOCR cho bảng hóa đơn

VietOCR đọc sáu trường sản phẩm từ ảnh chữ đã cắt. Bộ bàn giao có 4.162 crop Train, 452 crop Validation và checkpoint epoch 3 được chọn theo CER của tên sản phẩm.

| Hạng mục | Đường dẫn |
| --- | --- |
| Báo cáo | [PDF](VietReceipt_Fine_Tune_VietOCR.pdf) · [Word](VietReceipt_Fine_Tune_VietOCR.docx) |
| Mã nguồn và hướng dẫn | [table_ocr](table_ocr) · [Cách chạy lại](table_ocr/README.md#chạy-lại) |
| Dataset đã xử lý | [Crop PNG và nhãn TSV](table_ocr/dataset) · [Thống kê dataset](table_ocr/dataset/dataset_summary.json) |
| Checkpoint | [best.pth](table_ocr/runs/official_to_table/best.pth) · [Metadata](table_ocr/runs/official_to_table/best_checkpoint.json) |
| Training log và kết quả | [Log](table_ocr/runs/official_to_table/training_log.jsonl) · [Kết quả trước và sau](table_ocr/RESULTS.md) · [So sánh JSON](table_ocr/runs/official_to_table/comparison.json) |

Trên 438 trường Validation có crop, Exact Match tăng từ 91,78% lên 96,35% và CER giảm từ 2,37% xuống 0,75%. Đây là đánh giá nhận dạng chữ từ crop. Đánh giá đầu cuối cần tích hợp TATR và chạy trên Test.

Mã VietOCR trong `source-goc` dựa trên [pbcquoc/vietocr](https://github.com/pbcquoc/vietocr) và đi kèm [giấy phép Apache 2.0](models/ocr/HEADER-CHECKPOINT-PRIMARY/source-goc/LICENSE).
