# Fine-tune VietOCR cho bảng hóa đơn

VietOCR đọc sáu trường sản phẩm từ ảnh chữ đã cắt. Bộ bàn giao có 4.162 crop Train, 452 crop Validation và checkpoint epoch 3 được chọn theo CER của tên sản phẩm.

| Hạng mục | Đường dẫn |
| --- | --- |
| Báo cáo | [PDF](VietReceipt_Fine_Tune_VietOCR.pdf) · [Word](VietReceipt_Fine_Tune_VietOCR.docx) |
| Mục lục và cách đọc dữ liệu | [Hướng dẫn thư mục](HUONG_DAN_THU_MUC.md) · [Bài giải thích Row Grouping](giang_giai_muc_2_row_grouping.md) · [Bài giải thích TATR](giang_giai_muc_III_2_table_transformer.md) |
| Mã nguồn và hướng dẫn | [table_ocr](table_ocr) · [Cách chạy lại](table_ocr/README.md#chạy-lại) |
| Dữ liệu dùng để tạo crop | [Ảnh hóa đơn và nhãn COCO](data/processed/training_dataset) · [Nhãn chi tiết, bbox hàng và polygon OCR](data/processed/vietnamese_bill) · [Manifest bàn giao](HANDOFF_ASSET_MANIFEST.json) |
| Dataset đã xử lý | [Crop PNG và nhãn TSV](table_ocr/dataset) · [Thống kê dataset](table_ocr/dataset/dataset_summary.json) |
| Kiểm tra chất lượng | [QA cuối](table_ocr/qa/final) · [Quyết định duyệt](table_ocr/review_decisions.json) · [Các mẫu và đề xuất](table_ocr/qa) |
| Checkpoint | [Đã fine-tune ở epoch 3](table_ocr/runs/official_to_table/best.pth) · [Pretrained chính thức](table_ocr/pretrained/vgg-seq2seq.pth) · [Checkpoint POS dùng để đối chiếu](models/ocr/HEADER-CHECKPOINT-PRIMARY/models/vietocr-pos/checkpoint.pth) |
| Training log và kết quả | [Log](table_ocr/runs/official_to_table/training_log.jsonl) · [Kết quả trước và sau](table_ocr/RESULTS.md) · [So sánh JSON](table_ocr/runs/official_to_table/comparison.json) |

Trên 438 trường Validation có crop, Exact Match tăng từ 91,78% lên 96,35% và CER giảm từ 2,37% xuống 0,75%. Đây là đánh giá nhận dạng chữ từ crop. Đánh giá đầu cuối cần tích hợp TATR và chạy trên Test.

Mã VietOCR trong `source-goc` dựa trên [pbcquoc/vietocr](https://github.com/pbcquoc/vietocr) và đi kèm [giấy phép Apache 2.0](models/ocr/HEADER-CHECKPOINT-PRIMARY/source-goc/LICENSE).

Nguồn ảnh và nhãn chuẩn là **Vietnamese Bill Extraction VLM Dataset**. Thẻ dataset ghi giấy phép MIT. Gói này dùng phần Train và Validation tiếng Việt đã bàn giao, kèm nhãn COCO và kết quả OCR của dự án. [Dataset gốc trên Hugging Face](https://huggingface.co/datasets/minhduc168/dataset-origin-vlm-extract-bill)
