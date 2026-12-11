# Trong thư mục VietReceipt Table Handover có gì?

Thư mục này chứa **bộ dữ liệu hóa đơn dùng để xác định vị trí hàng sản phẩm** và **phần VietOCR đã được fine-tune để đọc chữ trong từng trường của hàng**. Ví dụ, Table Transformer (TATR) tìm hình chữ nhật bao quanh một hàng sản phẩm. Khi vùng tên hàng đã được tách thành ảnh chữ nhỏ, VietOCR đọc ảnh đó và trả về chuỗi như `PREDSTAD 20mg`.

Nếu mới mở thư mục, hãy xem [ví dụ một hóa đơn](#theo-dấu-một-hóa-đơn-bill_107) bên dưới. Muốn xem **đã làm được gì**, mở [RESULTS.md](table_ocr/RESULTS.md). Muốn xem **chạy mã thế nào**, mở [README.md của table_ocr](table_ocr/README.md).

## Bản đồ thư mục

| Mở ở đâu? | Bên trong có gì? |
| --- | --- |
| [`HANDOFF_ASSET_MANIFEST.json`](HANDOFF_ASSET_MANIFEST.json) | Danh sách 2.773 đường dẫn của gói bàn giao, số ảnh và số hàng theo split, cùng SHA-256 của checkpoint POS. Khi kiểm tra thư mục, cả 2.773 đường dẫn đều có file. Danh sách này ghi phạm vi gói bàn giao ban đầu. |
| [`data/processed/`](data/processed/) | Ảnh hóa đơn, nhãn chuẩn, tọa độ hàng sản phẩm và kết quả OCR đã lưu. Đây là đầu vào để tạo bộ ảnh chữ. |
| [`models/ocr/`](models/ocr/) | Gói VietOCR POS bàn giao sẵn, gồm trọng số, cấu hình và mã VietOCR mà phần Table sử dụng. |
| [`table_ocr/`](table_ocr/) | Phần làm trong chat **Fine-tune VietOCR for invoice tables**. Có mã tạo crop, dữ liệu huấn luyện, kiểm tra chất lượng, checkpoint chính thức, checkpoint đã fine-tune và kết quả. |
| [`giang_giai_muc_2_row_grouping.md`](giang_giai_muc_2_row_grouping.md) | Bài giảng từ chat **Soạn file giải thích kiến thức**. Giải thích cách gom các vùng chữ OCR thành hàng sản phẩm, kể cả khi tên hàng được in trên nhiều dòng. |
| [`giang_giai_muc_III_2_table_transformer.md`](giang_giai_muc_III_2_table_transformer.md) | Bài giảng tiếp theo về TATR, từ ảnh qua ResNet-18, Transformer và object queries đến dự đoán box. Hai bài dùng ví dụ giả lập. `hocdo.md` và `group_vietnamese_rows.py` được nhắc trong bài giảng hiện nằm ngoài phạm vi thư mục này. |
| [`table_ocr/requirements.txt`](table_ocr/requirements.txt) | Phiên bản phụ thuộc để tạo lại môi trường Python CPU dùng trong thí nghiệm. |

## 1. Dữ liệu bàn giao trong `data/processed/`

| Đường dẫn | Đọc gì trong đó? |
| --- | --- |
| [`training_dataset/images/train/`](data/processed/training_dataset/images/train/) và [`images/val/`](data/processed/training_dataset/images/val/) | Ảnh hóa đơn `viet_bill_NNN.png`. Train có **606 ảnh**, Validation có **78 ảnh**. |
| [`instances_train.json`](data/processed/training_dataset/annotations/instances_train.json) và [`instances_val.json`](data/processed/training_dataset/annotations/instances_val.json) trong `training_dataset/annotations/` | Nhãn COCO cho lớp `product_row`. Mục `images` tra tên ảnh và ID, mục `annotations` ghép `image_id` với box `[x, y, rộng, cao]` tính bằng pixel. Có **2.078 box hàng Train** và **215 box hàng Validation**. Hai file này xác định hóa đơn thuộc split nào. |
| [`vietnamese_bill/annotations/bill_NNN.json`](data/processed/vietnamese_bill/annotations/) | Nhãn văn bản gốc. `master_data` chứa các hàng với sáu trường STT, tên hàng hoặc dịch vụ, đơn vị tính, số lượng, đơn giá và thành tiền. Có trường bị để trống trong nhãn gốc. |
| [`vietnamese_bill/row_dataset/rows/bill_NNN_rows.json`](data/processed/vietnamese_bill/row_dataset/rows/) | Kết quả gom vùng chữ vào từng hàng. Lưu box `[x_min, y_min, x_max, y_max]`, ID vùng chữ và nhãn ghép theo hàng. Trạng thái `PENDING_MANUAL_QA` cho biết bản gom hàng cần rà soát thủ công. |
| [`vietnamese_bill/row_dataset/ocr/bill_NNN_ocr.json`](data/processed/vietnamese_bill/row_dataset/ocr/) | Kết quả OCR cũ theo trang. Mỗi vùng chữ có ID, chuỗi OCR, độ tin cậy và polygon với tọa độ chuẩn hóa theo kích thước ảnh. Polygon giúp tìm chỗ cắt ảnh. Chuỗi đích để học lấy từ `master_data`. |

`data/processed/` chứa phần tiếng Việt đã lọc cho Train và Validation. Bộ Test gốc và checkpoint TATR không có trong thư mục hiện tại. Trong bài toán đầy đủ, **TATR tìm hàng → bước tách trường tìm vùng chữ → VietOCR đọc crop**. Việc tạo dữ liệu huấn luyện trong gói này dùng box có sẵn, polygon OCR và nhãn chuẩn để ghép ảnh với chữ.

### Theo dấu một hóa đơn `bill_107`

1. Mở [ảnh `viet_bill_107.png`](data/processed/training_dataset/images/train/viet_bill_107.png). File COCO của Train ghi ảnh có `id: 360` và box hàng thứ ba là `[19, 127, 514, 28]`.
2. Mở [nhãn `bill_107.json`](data/processed/vietnamese_bill/annotations/bill_107.json). Trong `master_data`, mục có `stt: "3"` ghi tên chuẩn **PREDSTAD 20mg**.
3. Mở [`bill_107_rows.json`](data/processed/vietnamese_bill/row_dataset/rows/bill_107_rows.json) và [`bill_107_ocr.json`](data/processed/vietnamese_bill/row_dataset/ocr/bill_107_ocr.json). Hàng 3 có box `[19, 127, 533, 155]` theo dạng hai góc. Đây là cùng hình chữ nhật với box COCO ở bước 1. Vùng chữ `p0_b000011` chứa cả số thứ tự và tên, được OCR cũ đọc thành `3.PREDSTAD20mg`.
4. Mở [crop tên hàng](table_ocr/dataset/crops/train/bill_107/bill_107-003-ten_dich_vu-L01.png) và tìm `bill_107-003-ten_dich_vu-L01` trong [`train.tsv`](table_ocr/dataset/train.tsv). Crop được cắt bỏ tiền tố STT. Cặp đưa vào huấn luyện là **ảnh chữ nhỏ → `PREDSTAD 20mg`**. Trong tên file, `003` là chỉ số hàng, `ten_dich_vu` là trường và `L01` là dòng chữ vật lý thứ nhất của trường.

## 2. Bộ crop và kiểm tra chất lượng trong `table_ocr/`

| File hoặc thư mục | Nội dung và cách dùng |
| --- | --- |
| [`dataset/crops/train/`](table_ocr/dataset/crops/train/) và [`dataset/crops/val/`](table_ocr/dataset/crops/val/) | Ảnh chữ nhỏ đã cắt, lần lượt **4.162** và **452** crop PNG, gom theo ID hóa đơn. Một hàng có nhiều trường và một trường có thể xuống nhiều dòng, nên số crop và số trường là hai đơn vị đếm khác nhau. |
| [`dataset/train.tsv`](table_ocr/dataset/train.tsv) và [`dataset/val.tsv`](table_ocr/dataset/val.tsv) | Mỗi dòng gồm đường dẫn crop tương đối với `dataset/`, dấu tab và chuỗi đích. Dùng để xem nhanh ảnh nào ghép với chữ nào. |
| [`train_crops.jsonl`](table_ocr/dataset/train_crops.jsonl) và [`val_crops.jsonl`](table_ocr/dataset/val_crops.jsonl) | Một bản ghi cho mỗi crop. Có ID trường, chỉ số dòng, tọa độ polygon, ảnh nguồn, nhãn gốc, transcript và hash của PNG. Dùng để truy vết cách tạo một ảnh cắt cụ thể. |
| [`train_fields.jsonl`](table_ocr/dataset/train_fields.jsonl) và [`val_fields.jsonl`](table_ocr/dataset/val_fields.jsonl) | Một bản ghi cho mỗi trường của mỗi hàng, kể cả khi chưa tạo được ảnh cắt. Xem `status` để biết trường đã được nhận, không khớp OCR, nhãn trống hay có lý do khác. |
| [`train_receipts.jsonl`](table_ocr/dataset/train_receipts.jsonl) và [`val_receipts.jsonl`](table_ocr/dataset/val_receipts.jsonl) | Một bản ghi cho mỗi hóa đơn, gồm tên ảnh gốc, số hàng và hash ảnh để kiểm tra tách split. |
| [`dataset_summary.json`](table_ocr/dataset/dataset_summary.json) | Tổng số ảnh, hàng, crop và thống kê theo trường, split và trạng thái tạo crop. |
| [`review_decisions.json`](table_ocr/review_decisions.json) | Các quyết định duyệt thủ công dùng khi dựng dataset, gồm trường được chấp nhận bổ sung và trường bị loại sau khi xem ảnh. |
| [`qa/`](table_ocr/qa/) và [`qa/final/`](table_ocr/qa/final/) | `sample_*.png` là các bảng ghép ảnh để xem mẫu. `sample_ids.json` ghi ID mẫu. `verification.json` ghi kiểm tra tự động. File QA ở ngay `qa/` là bản sớm có 4.080/393 crop. Mở [bản QA cuối](table_ocr/qa/final/verification.json) để đối chiếu bộ 4.162/452 crop dùng cho thực nghiệm. Kiểm tra bằng mắt dùng các mẫu và đề xuất duyệt. |
| `qa/train_proposals/`, `qa/val_proposals/`, `qa/train_unit_proposals/`, `qa/val_unit_proposals/` | Các đề xuất crop tên hàng và đơn vị tính theo split. Mỗi thư mục có `proposals.json` mô tả đề xuất, `crops/` chứa ảnh ứng viên và `proposal_*.png` để xem nhiều ứng viên cùng lúc. Kết quả duyệt nằm trong `review_decisions.json`. |

`JSONL` là định dạng mỗi dòng một bản ghi JSON. Có thể mở trong trình soạn thảo và tìm theo ID hóa đơn hoặc ID trường.

## 3. Mã Python trong `table_ocr/`

| File | Làm gì? |
| --- | --- |
| [`build_dataset.py`](table_ocr/build_dataset.py) | Đọc hai split COCO, ghép hàng và polygon OCR với nhãn gốc, áp dụng quyết định duyệt rồi tạo crop, TSV và các bảng JSONL. |
| [`geometry.py`](table_ocr/geometry.py) | Đổi tọa độ polygon về pixel, xử lý hình học và cắt, nắn ảnh chữ. |
| [`review_candidates.py`](table_ocr/review_candidates.py) và [`qa.py`](table_ocr/qa.py) | File đầu tạo ảnh và danh sách đề xuất để duyệt. File sau kiểm tra tính toàn vẹn dataset, transcript, hash, split và tạo bảng ảnh lấy mẫu. |
| [`experiment.py`](table_ocr/experiment.py) | Chạy đánh giá trước huấn luyện, fine-tune, chọn checkpoint theo Validation và lưu log, dự đoán, báo cáo. Có chế độ chỉ đánh giá. |
| [`metrics.py`](table_ocr/metrics.py) | Ghép dự đoán khi một trường có nhiều dòng. Tính lỗi ký tự (CER), lỗi từ (WER), tỷ lệ đúng nguyên trường (Exact Match) và tỷ lệ đúng giá trị số (Numeric Accuracy). |
| [`recognizer.py`](table_ocr/recognizer.py) | Nạp mô hình để đọc ảnh. `TableRecognizer.recognize(...)` nhận các crop đã cắt. `read_field(...)` nhận ảnh hóa đơn và các polygon đã tách cho một trường, rồi cắt và đọc theo thứ tự. |
| [`common.py`](table_ocr/common.py), [`__init__.py`](table_ocr/__init__.py) và [`requirements.txt`](table_ocr/requirements.txt) | `common.py` chứa đường dẫn, tên trường và hàm dùng chung. `__init__.py` đánh dấu gói Python. `requirements.txt` ghi phiên bản các thư viện cần cài. |

## 4. Ba file trọng số và kết quả chạy

| Trọng số | Vai trò |
| --- | --- |
| [`table_ocr/pretrained/vgg-seq2seq.pth`](table_ocr/pretrained/vgg-seq2seq.pth) | VietOCR VGG19-BN + Seq2Seq pretrained chính thức, bản phát hành v0.3.2. Dùng để đo kết quả ban đầu và khởi tạo fine-tune. |
| [`table_ocr/runs/official_to_table/best.pth`](table_ocr/runs/official_to_table/best.pth) | VietOCR đã fine-tune cho sáu trường sản phẩm. Lần chạy giữ cố định CNN VGG19-BN, cập nhật Seq2Seq và chọn epoch 3 theo CER tên sản phẩm trên Validation. Đây là file trọng số để thử recognizer Table. |
| [`models/ocr/HEADER-CHECKPOINT-PRIMARY/models/vietocr-pos/checkpoint.pth`](models/ocr/HEADER-CHECKPOINT-PRIMARY/models/vietocr-pos/checkpoint.pth) | Checkpoint POS thử nghiệm từ gói bàn giao. Đã được đánh giá riêng trên cùng bộ crop để tham chiếu. Lịch sử của checkpoint có dùng các hóa đơn development đã xem trước. |

Trong [gói `HEADER-CHECKPOINT-PRIMARY/`](models/ocr/HEADER-CHECKPOINT-PRIMARY/), `checkpoint_ocr.py` bọc nhận dạng bằng checkpoint bàn giao, `setup_runtime.py` chuẩn bị môi trường chạy và `requirements-checkpoint.txt` liệt kê phụ thuộc của gói. Trong `models/vietocr-pos/`, `base.yml` và `vgg-seq2seq.yml` là cấu hình model, `checkpoint.json` mô tả nguồn gốc, trạng thái và hash của checkpoint POS. `source-goc/vietocr/` chứa mã VietOCR đóng kèm, gồm đọc dữ liệu (`loader/`), kiến trúc (`model/`), tối ưu (`optim/`), tiện ích (`tool/`) và các điểm vào `train.py`, `predict.py`. Mã Table trong `recognizer.py` dùng lại phần kiến trúc và cấu hình này.

| File kết quả | Đọc để biết gì? |
| --- | --- |
| [`RESULTS.md`](table_ocr/RESULTS.md) | Bảng kết quả theo từng trường, tỷ lệ trường có crop và các trường hợp lỗi đã tìm thấy. |
| [`runs/official_to_table/`](table_ocr/runs/official_to_table/) | `run_config.json` ghi cấu hình chạy. `training_log.jsonl` ghi quá trình train. `best_checkpoint.json` ghi epoch và hash của `best.pth`. `checkpoint_verification.json` lưu kết quả kiểm tra nạp lại checkpoint và tái tạo 452 dự đoán crop. |
| [`comparison.json`](table_ocr/runs/official_to_table/comparison.json) và các file `*_metrics.json` | So sánh pretrained chính thức với fine-tune và lưu điểm chi tiết của mỗi lượt. Tiền tố `baseline_` là trước fine-tune, `fine_tuned_` là sau fine-tune. |
| `*_crop_predictions.jsonl` và `*_field_predictions.jsonl` | Dự đoán từng ảnh chữ và dự đoán cả trường sau khi ghép các dòng. Có thể tìm theo ID để xem chữ mô hình trả về cạnh nhãn gốc. |
| [`runs/pos_eval/`](table_ocr/runs/pos_eval/) | Cấu hình, log và kết quả của phép đánh giá riêng cho checkpoint POS. Tên file `training_log.jsonl` được dùng chung, lần chạy POS ở chế độ `eval_only`. |

Trên **438 trường Validation đã có crop**, Exact Match tăng từ **91,78% lên 96,35%**. Với tên hàng, kết quả tăng từ **77,27% lên 93,94%** trên **66/215** trường tên Validation có crop. Nhóm tên chưa gặp trong Train có **30/33** dự đoán đúng sau fine-tune, tương ứng **90,91%**. Mốc **42,61%** trong chat trước đo pipeline trích xuất cũ trên đầu vào khác. Đánh giá toàn hệ thống từ ảnh hóa đơn trên Test sau khi nối TATR, tách trường và VietOCR vẫn đang để ngỏ. [Báo cáo kết quả và coverage](table_ocr/RESULTS.md)
