# VietOCR cho VietReceipt Table

Module nhận dạng chữ cho sáu trường `stt`, `ten_dich_vu`, `don_vi_tinh`, `so_luong`, `don_gia`, `thanh_tien`. Bbox dòng sản phẩm do TATR cung cấp ở bước tích hợp. Recognizer nhận crop một dòng vật lý hoặc danh sách polygon theo thứ tự đọc của một trường.

[Kết quả thực nghiệm](RESULTS.md) · [Checkpoint epoch 3](runs/official_to_table/best.pth) · [Kiểm tra nạp lại checkpoint](runs/official_to_table/checkpoint_verification.json)

## Dữ liệu

- Hai file COCO quyết định split. Dataset đối chiếu bbox, kích thước ảnh, ID nguồn, ID lượt OCR và `master_data` từ bộ handoff trước khi cắt. Train có 606 ảnh và 2.078 sản phẩm. Validation có 78 ảnh và 215 sản phẩm.
- Transcript lấy từ `master_data`. Mỗi crop có trường `gold_raw` nguyên văn, nguồn, polygon tuyệt đối, block ID và SHA-256. Transcript recognizer dùng Unicode NFC và bỏ khoảng trống đầu cuối. Tên nhiều dòng được chia theo dòng vật lý, rồi ghép lại theo `line_index` khi đánh giá trường. Bộ cuối có 4.162 crop Train, 452 crop Validation và 113 tên có nhiều dòng.
- Chấp nhận khớp toàn dòng. Riêng tên cho phép căn khi OCR chỉ khác khoảng trắng hoặc tách STT nếu ảnh có khe dọc rõ ràng. Duyệt trực quan bổ sung 45 tên và 100 đơn vị tính khi chữ trong crop khớp nhãn đã có, và loại 4 trường có lỗi crop. Quyết định nằm trong [review_decisions.json](review_decisions.json). Lý do các trường chưa có crop nằm trong `*_fields.jsonl`.
- [Dataset](dataset) chứa crop PNG và cặp `đường_dẫn<TAB>transcript` trong `train.tsv` và `val.tsv`. Kiểm tra đọc ảnh, hash, tính toàn vẹn transcript và split nằm trong [verification.json](qa/final/verification.json). Các montage QA lấy mẫu theo trường và phương pháp căn chữ. QA tự động xác minh toàn bộ file. QA trực quan dùng mẫu và các đề xuất manual, nên vẫn có thể còn crop lỗi ngoài mẫu.
- Khớp dựa trên OCR cũ và nhãn làm tập Validation có thiên lệch chọn mẫu. Báo cáo luôn kèm coverage theo trường và coverage tên chưa gặp.

## Chạy lại

Chạy từ thư mục gốc repo với Python 3.12. Cấu hình và mã VietOCR được đặt trong `models/ocr/HEADER-CHECKPOINT-PRIMARY`. Hai lệnh đánh giá và fine-tune bên dưới dùng crop có sẵn trong repo và trọng số khởi tạo chính thức tải từ GitHub. Phần tích hợp bên dưới dùng thẳng `best.pth` trong repo.

```powershell
python -m pip install -r table_ocr/requirements.txt
New-Item -ItemType Directory -Force table_ocr/pretrained | Out-Null
Invoke-WebRequest https://github.com/pbcquoc/vietocr/releases/download/v0.3.2/vgg-seq2seq.pth -OutFile table_ocr/pretrained/vgg-seq2seq.pth
python -m table_ocr.experiment --output table_ocr/runs/official_eval --eval-only
python -m table_ocr.experiment --output table_ocr/runs/official_to_table_repeat --device cpu --epochs 8 --batch-size 32 --torch-threads 6
```

Để dựng lại crop bằng `python -m table_ocr.build_dataset --output table_ocr/dataset_rebuilt`, cần cây `data/processed` từ gói bàn giao gốc. Số liệu đối chiếu từ lần chạy checkpoint POS có trong [runs/pos_eval](runs/pos_eval). Để chạy lại phép đo POS, cần checkpoint POS tương ứng từ gói bàn giao gốc.

VietOCR gốc dùng VGG19-BN + Seq2Seq, ảnh RGB cao 32 px, rộng 32–512 px và giải mã greedy. Bản phát hành chính thức dùng để đo baseline và khởi tạo huấn luyện. Checkpoint POS bàn giao là một mốc đối chiếu riêng, với provenance ghi nhận đã xem hóa đơn development và chưa có xác nhận độc lập. [VietOCR và định dạng huấn luyện](https://github.com/pbcquoc/vietocr) · [Nguồn checkpoint chính thức](https://github.com/pbcquoc/vietocr/releases/tag/v0.3.2)

Huấn luyện giữ cố định cả CNN, cập nhật encoder GRU, attention và decoder bằng AdamW. Chọn checkpoint theo CER tên sản phẩm Validation, sau đó dùng CER toàn bộ trường để phá hòa. Batch gom theo chiều rộng resize để giữ preprocessing của mô hình. `run_config.json` ghi seed, thiết bị, hash dữ liệu, hash checkpoint và tham số. `training_log.jsonl` ghi loss và metrics theo epoch.

## Đọc các chỉ số

- CER và WER dùng tổng khoảng cách Levenshtein chia tổng số ký tự hoặc từ của nhãn. Từ được tách theo khoảng trắng. Exact Match giữ dấu, chữ hoa/thường và dấu câu sau NFC và gom khoảng trắng.
- Numeric Accuracy áp dụng cho STT, số lượng, đơn giá và thành tiền. Đối chiếu giá trị `Decimal`. STT là số nguyên. Số lượng chấp nhận dấu chấm hoặc phẩy thập phân. Với tiền, chuỗi nhóm ba chữ số dùng cùng dấu được hiểu là phân cách hàng nghìn. Dấu khác ở cuối có thể là dấu thập phân. Hậu tố `đ`, `₫`, `VND` và `VNĐ` được bỏ trong phép đo số. Báo cáo ghi mẫu số bằng `numeric_eligible` và số nhãn phân tích không được bằng `numeric_unparseable_gold`.
- `field_metrics` là kết quả trên trường đã có crop. `crop_metrics` tính theo dòng vật lý. `available_crop_pipeline_metrics` đặt dự đoán rỗng cho trường có nhãn nhưng chưa có crop, giúp thấy ảnh hưởng của coverage khi dùng bộ crop hiện tại.
- Tên chưa gặp được đối chiếu với toàn bộ tên gốc Train sau NFC, gom khoảng trắng và `casefold`. `unseen_in_training_crops` ghi thêm trường hợp tên không xuất hiện trong bộ crop thực sự dùng để fine-tune.

## Tích hợp TATR

TATR trả bbox dòng sản phẩm trong ảnh gốc. Bước phân cột hoặc text detector cần trả polygon đã tách đúng trường và đúng dòng chữ. Dùng chung hệ tọa độ pixel tuyệt đối với ảnh đầu vào. Polygon có thứ tự đỉnh trên-trái, trên-phải, dưới-phải, dưới-trái.

```python
from PIL import Image
from table_ocr.recognizer import TableRecognizer

reader = TableRecognizer("table_ocr/runs/official_to_table/best.pth", device="cpu")
with Image.open("receipt.png") as image:
    result = reader.read_field(image, name_line_polygons)
    name = result["text"]
```

Nếu pipeline có sẵn crop, dùng `reader.recognize([crop1, crop2])`. `mean_token_prob` là xác suất token trung bình chưa hiệu chuẩn. Đánh giá toàn hệ thống sau tích hợp cần chạy trên Test gốc với bbox TATR và quy tắc phân trường tại inference.
