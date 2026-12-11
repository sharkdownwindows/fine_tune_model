# Giảng giải mục 2 · Kiến thức cần tìm hiểu về Row Grouping

Phạm vi bài giảng là mục **II.2 — Kiến thức cần tìm hiểu** trong `hocdo.md`. Năm phần dưới đây giải thích cách VietReceipt đi từ các vùng chữ OCR đến một bounding box bao quanh từng hàng sản phẩm. Các bước được đối chiếu với bản `group_vietnamese_rows.py` nằm cùng thư mục với tài liệu nguồn. Tất cả số liệu trên hóa đơn minh họa đều là giả lập.

Giả sử JSON ghi một sản phẩm là **Sữa tươi không đường 1L**, có số thứ tự `12`. Trên ảnh, cửa hàng in `12. Sữa tươi` ở dòng đầu, `không đường 1L` ở dòng dưới và `25.000` ở cột thành tiền. OCR có thể trả về ba vùng chữ riêng. Hai dòng in và ô thành tiền cùng thuộc **một hàng sản phẩm**. Đây là khác biệt giữa *visual row* (dòng nhìn thấy trên ảnh) và *logical row* (hàng thông tin của một sản phẩm).

## 2.1. OCR · Lấy chữ và vị trí từ ảnh hóa đơn

**Optical Character Recognition (OCR)** chuyển chữ trên ảnh thành văn bản máy có thể xử lý. Một pipeline OCR thường có hai bước.

| Bước | Câu hỏi cần trả lời | Ví dụ |
| --- | --- | --- |
| Text detection | Chữ nằm ở đâu trên ảnh? | Tìm được đa giác quanh vùng `12. Sữa tươi` |
| Text recognition | Vùng ảnh đó ghi gì? | Đọc vùng ảnh thành `12. Sữa tu0i`, với số `0` do nhận dạng nhầm |

Một **OCR block** thường chứa chuỗi nhận dạng, tọa độ đa giác (*polygon*) và điểm tin cậy. Một số hệ thống xuất riêng điểm phát hiện vùng chữ và điểm nhận dạng nội dung. [Tài liệu pipeline OCR của PaddleOCR](https://www.paddleocr.ai/v3.0.0/en/version3.x/pipeline_usage/OCR.html)

Vị trí có thể đúng trong khi chuỗi nhận dạng có lỗi. Khi đó vùng chữ vẫn hữu ích để dựng box, miễn là thuật toán ghép được nó với sản phẩm. Ngược lại, nếu bước detection bỏ sót ô `25.000`, bước grouping thiếu block để đưa ô đó vào box. Script tái sử dụng kết quả OCR có sẵn hoặc gọi `LiveReader` để đọc ảnh. Khi phân nhóm, nó dùng ID, văn bản và polygon của block. Điểm tương đồng với tên trong JSON được tính ở bước sau.

## 2.2. Bounding box · Đưa tọa độ về ảnh gốc

Tọa độ ảnh có gốc ở góc trên bên trái, `x` tăng sang phải và `y` tăng xuống dưới. Trong script, polygon OCR được chuẩn hóa theo chiều rộng `W` và chiều cao `H` của ảnh. Với mỗi điểm chuẩn hóa `(u, v)`, tọa độ pixel tương ứng là:

```text
x = u × W
y = v × H
```

Ví dụ ảnh rộng `1000` px và cao `640` px. Điểm `(0.08, 0.3125)` tương ứng với `(80, 200)` px. Giá trị chuẩn hóa mô tả vị trí tương đối theo từng trục. Điều kiện để phép đổi đúng là dùng kích thước của chính ảnh mà OCR tham chiếu. `group_rows()` kiểm tra kích thước ghi trong JSON OCR khớp với ảnh mở từ đĩa.

**Polygon** giữ các đỉnh của vùng chữ nên có thể biểu diễn một vùng bị nghiêng. **Bounding box** trong script là hình chữ nhật song song với các trục ảnh, lấy theo các tọa độ nhỏ nhất và lớn nhất của polygon. `bbox()` làm tròn xuống ở cạnh trái/trên, làm tròn lên ở cạnh phải/dưới, đồng thời giới hạn các cạnh này theo biên ảnh. Sau đó script bỏ box có chiều rộng hoặc chiều cao bằng 0 hay âm. Mốc `x = W` và `y = H` biểu diễn biên phải và biên dưới của hình chữ nhật.

Với polygon `[(0.082, 0.3125), (0.300, 0.320), (0.298, 0.34375), (0.080, 0.3375)]` trên ảnh ví dụ, ta có box `[80, 200, 300, 220]`.

| Đại lượng | Cách tính từ `XYXY = [x_min, y_min, x_max, y_max]` | Kết quả |
| --- | --- | --- |
| Chiều rộng `w` | `x_max − x_min` | `220` px |
| Chiều cao `h` | `y_max − y_min` | `20` px |
| Tâm `(cx, cy)` | `((x_min + x_max)/2, (y_min + y_max)/2)` | `(190, 210)` |
| `XYWH` | `[x_min, y_min, w, h]` | `[80, 200, 220, 20]` |

Trong `XYWH` ở đây, `(x, y)` là góc trên trái. Muốn đổi ngược sang `XYXY`, lấy `x_max = x + w` và `y_max = y + h`.

**Hợp nhiều box.** Với nhóm box ở định dạng `XYXY`, lấy `min(x_min)`, `min(y_min)`, `max(x_max)` và `max(y_max)`. Kết quả là hình chữ nhật song song trục nhỏ nhất chứa toàn bộ các box. Khoảng trắng giữa tên hàng và cột tiền vẫn nằm bên trong. Phần 2.5 sẽ tính box này cho hóa đơn minh họa.

## 2.3. Text normalization · Làm cho hai chuỗi dễ so sánh

Tên trong JSON và chữ đọc từ ảnh có thể khác về chữ hoa, dấu, khoảng trắng và ký tự ngăn cách. `normalize()` tạo cùng một dạng để so khớp, trên cả tên chuẩn lẫn chuỗi OCR.

| Bước | Chuỗi OCR trong ví dụ |
| --- | --- |
| Chuỗi đọc được | `12. SỮA TU0I` |
| Chuyển chữ thường | `12. sữa tu0i` |
| Tách ký tự bằng Unicode `NFKD`, bỏ dấu kết hợp và đổi `đ` thành `d` khi có | `12. sua tu0i` |
| Chỉ giữ chữ và số | `12suatu0i` |
| Trong `name_score()`, bỏ tiền tố STT nếu khớp `stt` trong JSON | `suatu0i` |

Với `NFKD`, một chữ như `ữ` được tách thành chữ gốc `u` và các dấu kết hợp. Ký tự `đ` cần phép thay riêng. Chữ số trong tên vẫn được giữ, nên `Sữa tươi 1L` và `Sữa tươi 2L` còn khác nhau ở bước này. [Tài liệu Python về `unicodedata.normalize()`](https://docs.python.org/3/library/unicodedata.html#unicodedata.normalize)

Lỗi `0` thay cho `o` vẫn còn sau khi chuẩn hóa, nên cần so khớp gần đúng. Bỏ dấu cũng có thể làm hai từ khác nhau trùng chuỗi, chẳng hạn `cà` và `cá`. Quy tắc bỏ STT trong code dùng `startswith()` trên chuỗi đã chuẩn hóa. Nếu tên thật bắt đầu bằng chính chữ số của STT, chẳng hạn tên `7 Up` và `stt = 7` nhưng OCR chỉ trả vùng tên, quy tắc có thể cắt mất `7`.

## 2.4. Fuzzy string matching · Chọn block chứa đầu tên sản phẩm

**So khớp gần đúng** cho phép một block còn lỗi nhận dạng vẫn được xem là ứng viên cho tên sản phẩm. `difflib.SequenceMatcher` tìm các đoạn khớp theo thứ tự trong hai chuỗi. Với hai chuỗi có tổng độ dài lớn hơn 0, `.ratio()` trả về:

```text
similarity = 2 × M / (len(a) + len(b))
```

Trong đó `M` là tổng độ dài các đoạn khớp mà hàm tìm được. Điểm `1` biểu thị hai chuỗi giống hệt, điểm `0` biểu thị không có ký tự nào được ghép. Thứ tự truyền hai chuỗi có thể ảnh hưởng đến kết quả. [Tài liệu Python về `SequenceMatcher.ratio()`](https://docs.python.org/3/library/difflib.html#difflib.SequenceMatcher.ratio)

Trong ví dụ, tên đầy đủ đã chuẩn hóa là `suatuoikhongduong1l`, nhưng OCR block đầu tiên sau bỏ STT chỉ có `suatu0i`. Với `name_score()`, độ dài đem so là `n = min(len(name), len(candidate))`, tức `7`. Script lấy `7` ký tự đầu của cả hai chuỗi. Kết quả so sánh thay đổi như sau.

| Phép so | Kết quả | Điều xảy ra |
| --- | --- | --- |
| `suatuoi == suatu0i` | `False` | Một ký tự OCR sai đủ làm phép so chính xác thất bại |
| Điểm so tên đầy đủ với OCR block đầu | `12/26 ≈ 0.462` | Phần tên in ở dòng dưới làm chênh lệch độ dài |
| Điểm so hai tiền tố `suatuoi` và `suatu0i` | `12/14 ≈ 0.857` | Hai đoạn `suatu` và `i` khớp, tổng cộng 6 ký tự |

Script trả `0.0` khi `n` bằng `0` hoặc `n < min(5, len(name))`. Ví dụ, `sua` chỉ có 3 ký tự nên quá ngắn để làm ứng viên cho tên dài `suatuoikhongduong1l`. Script cũng đặt `autojunk=False` để tắt quy tắc tự động bỏ qua phần tử xuất hiện nhiều.

**Ngưỡng `0.75`** là điểm tối thiểu để ứng viên tốt nhất được chọn làm **anchor**, tức block dùng làm mốc cho hàng sản phẩm. Điểm bằng `0.75` đạt ngưỡng. Đây là tham số của thuật toán và biểu thị mức giống nhau của chuỗi. Nâng ngưỡng có thể loại nhiều mốc sai nhưng cũng làm mất một số mốc thật bị OCR lỗi. Hai sản phẩm `Sữa tươi ít đường` và `Sữa tươi không đường` đều có thể đạt `1.0` nếu block chỉ chứa `Sữa tươi`, nên cần xét thêm thứ tự và vị trí trên ảnh.

## 2.5. Spatial grouping · Từ anchor đến box của cả hàng

Script giả định danh sách sản phẩm trong JSON đi theo thứ tự từ trên xuống dưới trên hóa đơn. Nó dùng **tâm theo trục `y`** (`cy`) để xác định vị trí dọc của mỗi block, kể cả khi tên sản phẩm, số lượng và thành tiền nằm ở các cột khác nhau.

**Chọn thước đo khoảng cách.** Script lấy trung vị `H_med` của chiều cao các OCR block hợp lệ. Chẳng hạn với `[18, 20, 20, 22, 80]` px, trung vị là `20` px và trung bình là `32` px. Một block cao bất thường như tiêu đề ảnh ảnh hưởng ít hơn đến trung vị trong ví dụ này. Code dùng `δ = 0.6 × H_med` để điều chỉnh khoảng cách theo cỡ chữ của ảnh.

**Chọn anchor theo thứ tự sản phẩm.** Với mỗi sản phẩm, script xét các block có `cy > cy_anchor_trước + δ` kể từ sản phẩm thứ hai. Nó sắp ứng viên theo điểm tên giảm dần, rồi theo `cy` tăng dần khi điểm bằng nhau. Nếu ứng viên tốt nhất dưới `0.75` hoặc danh sách rỗng, script báo lỗi cho hóa đơn đó. Vì mỗi mốc được chốt trước khi xét sản phẩm kế tiếp, một mốc sai quá thấp có thể khiến hàng sau mất ứng viên đúng.

**Đặt ranh giới và gom block.** Hàng thứ `i` bắt đầu tại `start_i = cy_anchor_i − δ` và nhận các block có `start_i ≤ cy < start_(i+1)`. Phần lùi `δ` cho phép nhận một block cùng hàng có tâm hơi cao hơn mốc. Hàng cuối có cận trên `+∞` trên trục tọa độ `y`, tức nhận các block hợp lệ còn lại ở phía dưới. Trong mỗi hàng, block được sắp theo `cy` trước rồi theo `x_min` để có thứ tự từ trên xuống và ưu tiên bên trái khi cùng `cy`.

Giả sử có bốn block sau và tiền tố của hai tên sản phẩm đã xác định đúng hai anchor.

| Block | Box `XYXY` | `cy` | Vai trò |
| --- | --- | ---: | --- |
| `12. Sữa tu0i` | `[80, 200, 300, 220]` | 210 | Anchor hàng 1 |
| `25.000` | `[820, 202, 930, 222]` | 212 | Thành tiền hàng 1 |
| `không đường 1L` | `[82, 228, 285, 248]` | 238 | Phần tên xuống dòng của hàng 1 |
| `13. Bánh mì` | `[80, 316, 230, 336]` | 326 | Anchor hàng 2 |

Mỗi block cao `20` px nên `δ = 12` px. Từ đó `start_1 = 210 − 12 = 198` và `start_2 = 326 − 12 = 314`. Hàng 1 nhận các block có tâm `210`, `212` và `238` vì cả ba nằm trong `[198, 314)`. Hợp ba box cho box hàng sản phẩm **`[80, 200, 930, 248]`**, có chiều rộng `850` px và chiều cao `48` px. Kết quả bao được cả phần tên xuống dòng lẫn cột tiền.

Giả sử cuối ảnh có thêm block `Tổng cộng` với `cy = 420`. Quy tắc cận trên `+∞` sẽ gom block đó vào hàng 2. Nếu hóa đơn bị nghiêng mạnh, ô tiền cùng hàng có thể có `cy` lệch qua ranh giới sang hàng kế tiếp. Cả hai lỗi xuất phát từ việc dùng dải tọa độ `y` làm đại diện cho cấu trúc hàng.

## Tự kiểm tra

1. OCR đọc một dòng hoàn toàn đúng nhưng gộp vùng tên của hai sản phẩm vào cùng một polygon. Bước nào gây ra lỗi và điều gì có thể xảy ra với box hàng?
2. Ảnh rộng `1200` px, cao `600` px. Một box chuẩn hóa có `XYXY = [0.10, 0.20, 0.60, 0.30]`. Tính box `XYWH` theo pixel và tâm `cy`.
3. `SequenceMatcher` tìm được 6 ký tự khớp giữa hai tiền tố đều dài 8. Tính điểm và cho biết ứng viên tốt nhất có điểm này có đạt ngưỡng chọn anchor hay không.
4. Nếu `H_med = 20`, hai anchor có `cy = 120` và `cy = 160`, block có `cy = 148` thuộc hàng nào? Khoảng gán có dạng gì ở đúng biên?

**Đáp án**

1. Text detection gộp sai vùng chữ. Block mang một polygon duy nhất, nên nếu được gán vào một hàng thì box hàng có thể bao lấn sang hàng kia.
2. `XYXY = [120, 120, 720, 180]`, `XYWH = [120, 120, 600, 60]`, `cy = 150` px.
3. `2 × 6 / (8 + 8) = 0.75`. Ứng viên đạt ngưỡng tối thiểu và được chọn nếu đứng đầu trong các block thỏa điều kiện vị trí.
4. `δ = 12`, hai mốc bắt đầu là `108` và `148`. Dải hàng đầu là `[108, 148)`. Block đúng tại `148` được gán vào hàng thứ hai.
