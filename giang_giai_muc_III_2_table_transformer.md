# Giảng giải mục III.2 · Kiến thức nền tảng về Table Transformer

Tài liệu bám theo mục **III.2 — Kiến thức nền tảng cần nghiên cứu** trong `hocdo.md`. Bài giảng dùng checkpoint `microsoft/table-transformer-structure-recognition` và tiếp tục ví dụ trong [bài Row Grouping](giang_giai_muc_2_row_grouping.md). Hình bố cục, box và điểm dự đoán dưới đây đều là ví dụ giả lập.

Trên ảnh hóa đơn `1000 × 640` px, sản phẩm **Sữa tươi không đường 1L** được in thành hai dòng. Hai dòng tên và ô `25.000` thuộc cùng một hàng sản phẩm. Trong bài trước, Row Grouping dùng tên trong JSON và các block OCR để đề xuất box `[80, 200, 930, 248]`. Bây giờ, giả sử mô hình chỉ nhìn ảnh và phải dự đoán vị trí hàng.

```text
STT   Tên sản phẩm                    Thành tiền
12.   Sữa tươi                            25.000   ┐
      không đường 1L                               ┘  Cùng một hàng sản phẩm
13.   Bánh mì                             12.000      Hàng sản phẩm tiếp theo
```

## 2.1. Object Detection · Biểu diễn hàng sản phẩm bằng một box

Bốn bài toán khác nhau ở thông tin đầu ra mà ta muốn lấy từ cùng một ảnh.

| Bài toán | Đầu ra | Ví dụ trên hóa đơn |
| --- | --- | --- |
| Image Classification | Nhãn cho cả ảnh | Ảnh này thuộc lớp `hóa đơn bán lẻ` |
| Object Detection | Nhãn và bounding box của từng đối tượng | Một box cho hàng sữa, một box cho hàng bánh mì |
| Image Segmentation | Nhãn cho từng pixel hoặc mặt nạ cho từng đối tượng | Mặt nạ đánh dấu vùng thuộc mỗi hàng nếu cần ranh giới chi tiết |
| Table Structure Recognition | Các thành phần cấu trúc và cách chúng tạo thành bảng | Xác định hàng, cột, vùng tiêu đề và ô gộp để dựng cấu trúc bảng |

**Vì sao VietReceipt dùng Object Detection?** Số hàng thay đổi theo hóa đơn. Mỗi hàng logic có thể được chú thích bằng một hình chữ nhật bao quanh tên, số lượng và thành tiền của cùng một sản phẩm. Khi đó, mỗi hàng là một đối tượng thuộc lớp `product_row`, còn đầu ra cần học là một tập box. Với ví dụ trên, box hàng sữa phải bao cả dòng `không đường 1L`, dù dòng đó nằm thấp hơn ô thành tiền.

Table Structure Recognition là mục tiêu rộng hơn. Table Transformer (TATR) triển khai một phần của mục tiêu đó bằng cách phát hiện các thành phần như `table row` và `table column` trên ảnh. Pipeline trích xuất bảng có thể ghép cấu trúc này với văn bản lấy từ OCR hoặc PDF. Trong ví dụ, khoanh được box hàng sữa cho ta vị trí hàng. Đọc được `25.000` là bước nhận dạng văn bản riêng. [Kho mã chính thức của Microsoft](https://github.com/microsoft/table-transformer#table-transformer-tatr)

## 2.2. Kiến trúc · Từ ảnh đến dự đoán

```text
Ảnh RGB sau tiền xử lý
    ↓
ResNet-18 (CNN backbone) → feature map
    ↓
Chiếu đặc trưng và trải lưới thành chuỗi, kết hợp mã hóa vị trí 2D
    ↓
Transformer encoder → đặc trưng ảnh đã có ngữ cảnh
    ↓ cross-attention với các object queries trong decoder
Transformer decoder → một vector đầu ra cho mỗi query
    ├─ Classification head → điểm cho các lớp và no-object
    └─ Bounding box regression head → tọa độ box chuẩn hóa
```

Checkpoint đang xét dùng backbone **ResNet-18**, positional encoding kiểu sine và **125 object queries**. Đây là thông số của checkpoint nhận diện cấu trúc bảng được nêu trong `hocdo.md`. [Cấu hình checkpoint](https://huggingface.co/microsoft/table-transformer-structure-recognition/blob/main/config.json)

### Bước 1 · CNN backbone và feature map

CNN áp dụng các bộ lọc học được lên vùng ảnh lân cận để tạo đặc trưng. Các tầng đầu có thể phản ứng với nét chữ hoặc đường kẻ. Các tầng sâu kết hợp thông tin trên vùng rộng hơn. ResNet-18 là một mạng CNN dùng **residual connections**. Trong một khối đơn giản có dạng `y = x + F(x)`, nhánh tắt đưa đầu vào `x` đến đầu ra và nhánh còn lại học phần biến đổi `F(x)`. [Bài báo ResNet](https://arxiv.org/abs/1512.03385)

Đầu ra của backbone là một **feature map**, tức lưới các vector đặc trưng. Một vector mô tả thông tin từ một vùng của ảnh. Ví dụ, lưới giả lập `20 × 32` có `640` vị trí. Sau phép chiếu đổi số kênh và thao tác trải lưới (*flatten*), encoder nhận một chuỗi gồm `640` vector trong ví dụ này. Kích thước lưới thực tế phụ thuộc ảnh sau tiền xử lý và backbone. [Kiến trúc DETR, mục 3.2](https://arxiv.org/html/2005.12872#S3.SS2)

### Bước 2 · Positional encoding và encoder self-attention

**Positional encoding** bổ sung thông tin về vị trí hàng và cột của vector trên lưới đặc trưng. Nhờ đó, attention có tín hiệu để học các quan hệ như hai vùng ở gần cùng cao độ hoặc một vùng nằm phía dưới vùng khác. TATR dùng mã hóa vị trí cho đặc trưng ảnh để mô hình có thông tin hình học khi xử lý chuỗi đã trải phẳng. [Kiến trúc DETR và mã hóa vị trí](https://arxiv.org/html/2005.12872#S3.SS2)

Trong **encoder self-attention**, mỗi vị trí ảnh tổng hợp thông tin có trọng số từ các vị trí trong cùng chuỗi ảnh. Ví dụ, đặc trưng ở vùng `Sữa tươi` có thể nhận thông tin từ vùng tiếp nối ngay dưới và từ vùng giá phía bên phải. Nhờ vậy, vector đầu ra của encoder có thể chứa ngữ cảnh từ các vùng ở xa nhau. Ví dụ này minh họa một quan hệ mà mô hình có thể học từ dữ liệu. [Kiến trúc DETR, phần Transformer encoder](https://arxiv.org/html/2005.12872#S3.SS2)

### Bước 3 · Object queries và Transformer decoder

**Object query** là một vector học được, dùng để phân biệt một vị trí đầu ra trong tập dự đoán. Decoder xử lý các queries song song. Một query có thể cho ra box gần hàng sữa ở ảnh này và cho ra lớp `no-object` ở ảnh khác. Số thứ tự query cũng độc lập với STT in trên hóa đơn. [Bài báo DETR, phần Transformer decoder](https://arxiv.org/html/2005.12872#S3.SS2)

| Phép attention | Đọc thông tin từ đâu? | Tác dụng |
| --- | --- | --- |
| Self-attention trong encoder | Các vector đặc trưng ảnh khác | Bổ sung ngữ cảnh cho mỗi vị trí ảnh |
| Self-attention trong decoder | Các trạng thái query khác | Cho phép các dự đoán trao đổi thông tin với nhau |
| Cross-attention trong decoder | Đầu ra của encoder | Cho phép mỗi query tổng hợp bằng chứng từ các vùng ảnh liên quan |

Ví dụ, trạng thái của query `17` có thể tổng hợp đặc trưng từ vùng tên sản phẩm, dòng chữ ngay dưới và vùng thành tiền. Vector đầu ra của query này mang thông tin để hai head ước lượng loại đối tượng và vị trí của nó. Trong bài Row Grouping, *anchor* là một block OCR cụ thể được chọn bằng so khớp tên. Ở đây, vector *object query* được học trong quá trình huấn luyện. Khi suy luận, decoder giữ nguyên tham số đã học và cập nhật trạng thái của từng vị trí đầu ra dựa trên ảnh hiện tại. [Bài báo DETR, phần Transformer decoder](https://arxiv.org/html/2005.12872#S3.SS2)

### Bước 4 · Classification head và bounding box regression head

- **Classification head** biến vector của mỗi query thành các *logits*, tức điểm thô cho sáu lớp cấu trúc và lớp bổ sung `no-object`. Softmax chuyển các logits thành điểm lớp từ `0` đến `1` có tổng bằng `1` cho query đó.
- **Bounding box regression head** dự đoán bốn giá trị liên tục theo dạng `CXCYWH = [cx, cy, w, h]`, đã chuẩn hóa theo kích thước từng ảnh. `cx, cy` là tâm box. `w, h` là chiều rộng và chiều cao của box.

Với một ảnh, checkpoint này trả `logits` có kích thước `[1, 125, 7]` và `pred_boxes` có kích thước `[1, 125, 4]`. Mỗi query đều có một đầu ra tọa độ, kể cả query nghiêng về `no-object`. Sau hậu xử lý và lọc theo lớp cần dùng, số box hàng giữ lại có thể ít hơn nhiều so với 125. [API Table Transformer](https://huggingface.co/docs/transformers/model_doc/table-transformer#transformers.TableTransformerForObjectDetection) · [Cấu hình checkpoint](https://huggingface.co/microsoft/table-transformer-structure-recognition/blob/main/config.json)

Giả sử ta xem ba trong số 125 đầu ra. Bảng chỉ ghi lớp có điểm cao nhất cho từng query để minh họa.

| Query | Lớp có điểm cao nhất | Điểm giả lập | Diễn giải |
| --- | --- | ---: | --- |
| 17 | `table row` | 0.88 | Ứng viên cho hàng sữa, giữ lại nếu đạt ngưỡng điểm |
| 45 | `table column` | 0.92 | Ứng viên cho cột, nằm ngoài tập dự đoán hàng |
| 122 | `no-object` | 0.96 | Mô hình gán phần lớn điểm cho trạng thái không có đối tượng |

**Đổi box của query 17 về pixel.** Giả sử box chuẩn hóa là `[0.505, 0.350, 0.850, 0.075]`. Tách tâm và kích thước trước, rồi nhân tọa độ ngang với `W = 1000`, tọa độ dọc với `H = 640`.

```text
x_min = (0.505 − 0.850 / 2) × 1000 =  80
y_min = (0.350 − 0.075 / 2) ×  640 = 200
x_max = (0.505 + 0.850 / 2) × 1000 = 930
y_max = (0.350 + 0.075 / 2) ×  640 = 248
```

Kết quả `XYXY = [80, 200, 930, 248]` bao cả hai dòng tên và ô tiền trong ví dụ. Tọa độ được chọn để khớp với bài Row Grouping và giúp đối chiếu hai cách tạo box.

## 2.3. Pretrained Model và Fine-tuning · Chuyển từ bảng khoa học sang hóa đơn

| Khái niệm | Điều xảy ra trong VietReceipt |
| --- | --- |
| Pretrained model | Bắt đầu từ checkpoint đã học nhận diện cấu trúc bảng trên PubTables-1M |
| Transfer learning | Tái sử dụng kiến thức đã học cho bài toán mới, chẳng hạn tái sử dụng đặc trưng hình ảnh của backbone |
| Fine-tuning | Khởi tạo các thành phần tương thích từ checkpoint, điều chỉnh đầu ra cho `product_row` và tiếp tục cập nhật trọng số trên dữ liệu hóa đơn đã gán nhãn |
| Training from scratch | Khởi tạo toàn bộ mô hình từ đầu và học bằng dữ liệu của bài toán đích |

Fine-tuning là một cách thực hiện transfer learning. Dùng checkpoint trực tiếp để dự đoán rồi ánh xạ `table row` sang `product_row` cũng cho ta một baseline. Trọng số ở baseline này giữ nguyên, nên hành vi nhận diện vẫn phản ánh nhiệm vụ huấn luyện ban đầu.

**Khác biệt về ảnh đầu vào.** PubTables-1M gồm các bảng lấy từ bài báo khoa học. Ảnh hóa đơn có thể mờ, nghiêng, thiếu đường kẻ hoặc dùng khoảng cách giữa các cột để tổ chức thông tin. Đây là ví dụ về **domain shift**, khi kiểu ảnh mà mô hình gặp ở miền đích khác dữ liệu huấn luyện ban đầu. Một mô hình đã học các tín hiệu bố cục từ tài liệu khoa học có thể gặp khó khi các tín hiệu đó yếu đi trên ảnh hóa đơn. [Bài báo PubTables-1M](https://arxiv.org/abs/2110.00061)

**Khác biệt về quy tắc nhãn.** `table row` biểu thị một hàng trong cấu trúc bảng. `product_row` biểu thị toàn bộ thông tin thuộc một sản phẩm hoặc dịch vụ theo cách gán nhãn của VietReceipt. Giả sử checkpoint tạo một box `[80, 200, 930, 222]` cho dòng tên đầu và ô tiền, rồi tạo box `[82, 228, 285, 248]` cho dòng tên thứ hai. Ánh xạ cả hai từ `table row` sang `product_row` vẫn để lại hai box ở nguyên vị trí. Theo quy tắc VietReceipt, sản phẩm sữa chỉ có một box bao cả hai dòng và ô tiền. Tương tự, hàng tên cột `STT | Tên sản phẩm | Thành tiền` là một hàng cấu trúc. Tiêu chí VietReceipt chỉ tính các hàng sản phẩm hoặc dịch vụ. [Nhãn cấu trúc của PubTables-1M](https://github.com/microsoft/table-transformer#pubtables-1m)

**Fine-tuning tác động vào đâu?** Với box đích `[80, 200, 930, 248]`, dữ liệu huấn luyện cung cấp tín hiệu rằng cả phần tên xuống dòng và ô thành tiền thuộc về cùng một đối tượng `product_row`. Việc cập nhật trọng số có thể giúp mô hình điều chỉnh cả dự đoán lớp lẫn biên box cho quy tắc này. Mức cải thiện thực tế cần được đo bằng cách so sánh với baseline trên cùng tập đánh giá và cùng quy tắc gán nhãn.

## Tự kiểm tra

1. Một ảnh có hai sản phẩm, sản phẩm đầu in trên hai dòng. Cần bao nhiêu box `product_row` nếu cả hai sản phẩm đều được phát hiện đúng? Vì sao?
2. Trong cross-attention, decoder lấy bằng chứng từ đâu? Phép này khác self-attention trong decoder ở điểm nào?
3. Checkpoint có `125` queries và sáu lớp cấu trúc. Tại sao một ảnh có thể chỉ cho ra hai box hàng sau khi lọc? Tính kích thước `logits` cho một ảnh.
4. Ảnh rộng `1000` px, cao `640` px. Tính box `XYXY` theo pixel từ `CXCYWH = [0.50, 0.50, 0.80, 0.10]`.
5. Một hóa đơn mờ khiến mô hình bỏ sót hàng bánh mì. Ở ảnh rõ khác, mô hình tách một sản phẩm có tên xuống dòng thành hai box. Hiện tượng nào gợi ý khác biệt về ảnh đầu vào? Hiện tượng nào cần kiểm tra thêm quy tắc nhãn?

**Đáp án**

1. Hai box. Đối tượng là sản phẩm. Hai dòng chữ của sản phẩm đầu phải nằm trong cùng một box.
2. Cross-attention đọc đầu ra của encoder, tức đặc trưng ảnh có ngữ cảnh. Self-attention trong decoder trao đổi thông tin giữa các trạng thái query.
3. Mỗi query cho một dự đoán thô, có cả `no-object`. Sau khi chọn lớp hàng và lọc theo điểm, có thể chỉ còn hai box. `logits` có kích thước `[1, 125, 7]` vì lớp `no-object` bổ sung một đầu ra.
4. `XYXY = [100, 288, 900, 352]` px.
5. Ảnh mờ gợi ý khác biệt về đầu vào. Lỗi chia hai box cần kiểm tra xem mô hình có đang nhận diện theo từng dải chữ trong khi VietReceipt gán một hàng logic hay không. Một ảnh đơn lẻ mới cho thấy dạng lỗi, còn kết luận về nguyên nhân cần xem thêm mẫu tương tự.
