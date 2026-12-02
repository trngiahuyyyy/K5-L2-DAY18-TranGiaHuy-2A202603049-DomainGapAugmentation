# Báo cáo Day 18

Mã số: 2A202603049
Link fork GitHub: https://github.com/trngiahuyyyy/K5-L2-DAY18-TranGiaHuy-2A202603049-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab · GPU NVIDIA Tesla T4 (CUDA)

## 1. Dữ liệu và rà nhãn

Kết quả đối chiếu từ lệnh `python scripts/lab.py labels` so với nhãn YOLO26x gán sẵn:
- Tập `test_real` (24 ảnh): tổng `103 car`, `33 person` — **giữ nguyên 131, chỉnh 4, thêm 1, xóa 8** (11 ảnh có chỉnh sửa).
- Tập `real_train` (30 ảnh): tổng `131 car`, `13 person` — **giữ nguyên 138, chỉnh 3, thêm 3, xóa 36** (23 ảnh có chỉnh sửa).

Lỗi gán nhãn phổ biến nhất trên cả hai tập là model gán sẵn thường nhận nhầm phần đầu xe / nắp ca-pô của chính xe gắn camera hành trình ở sát mép dưới ảnh thành `car` (xóa rất nhiều box dạng này ở các ảnh như `r019.jpg`, `r024.jpg`, `r047.jpg`, `r050.jpg`, `r056.jpg`). Ngoài ra, nhãn gán sẵn đôi khi bỏ sót xe hoặc người ở xa, hoặc vẽ khung chưa sát phần nhìn thấy nên cần bổ sung và điều chỉnh lại như trên `r011.jpg`, `r028.jpg` và `r075.jpg`.

Trường hợp khó quyết định là các vật thể bị che khuất một phần (mặt hoặc nửa thân xe bị xe khác che) và các xe ở rất xa sát ngưỡng kích thước `12×12` pixel như trong `r028.jpg` và `r046.jpg`. Mình xử lý nhất quán theo quy tắc: chỉ vẽ khung ôm sát **phần nhìn thấy** (không kéo mở rộng sang phần bị che khuất), bỏ qua xe buýt và người đang đi xe đạp/xe máy. Tập `real_train` cũng cho thấy sự mất cân bằng lớp rõ rệt (`131 car` nhưng chỉ có `13 person`).

## 2. Baseline và domain gap

Domain gap (điểm AP50): 51.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 50.2 | 59.1 | 41.3 | 85.1 |
| synth_only | 48.4 | 53.1 | 43.7 | 100.0 |

Model `synth_only` đạt tuyệt đối `100.0` AP50 trên tập kiểm tra mô phỏng `test_synth`, nhưng tụt mạnh xuống còn `48.4` AP50 khi đánh giá trên ảnh thật `test_real` (domain gap lên tới `51.6` điểm AP50). Đáng chú ý là `synth_only` có Precision rất cao (`92.7%`) nhưng Recall chỉ đạt `37.5%`, cho thấy model bỏ sót hơn 60% vật thể thật; tuy nhiên lớp `person` của `synth_only` (`43.7`) lại nhỉnh hơn `real_only` (`41.3`) vì tập ảnh thật chỉ có 13 mẫu người.

Quan sát `results/synth_only_misses.jpg`, model bỏ sót rất nhiều xe ở xa, xe đỗ san sát bị che khuất và người đi bộ đứng đông trên `r028.jpg` và `r020.jpg`, đồng thời bỏ sót xe tải thùng trắng và nhóm người đi dưới bóng cây trên `r011.jpg` (thậm chí dự đoán nhầm phần đầu xe dashcam ở góc dưới trái). Khác biệt lớn giữa hai miền dữ liệu nằm ở điều kiện môi trường và kết cấu ảnh: thống kê từ `data/synth.csv` cho thấy một nửa ảnh CARLA là ban đêm (`224/448`) và một nửa có mưa (`224/448`), ánh sáng và bề mặt dựng 3D phẳng sạch, mật độ xe nhỏ ở xa thấp hơn nhiều so với ảnh đường phố ban ngày thực tế nhiều bóng râm và chồng lấn.

## 3. Quá trình thử nghiệm

Các thử nghiệm được thiết kế theo nguyên tắc đổi từng yếu tố, lọc ảnh mô phỏng theo điều kiện thời tiết trong `data/synth.csv`, rồi mở rộng từ augmentation đơn giản đến nâng cao và tối ưu tham số huấn luyện:

- **`thu1` (trộn 200 ảnh synthetic ngẫu nhiên, `real=1`, chưa aug):** Giả thuyết là bổ sung 200 ảnh mô phỏng sẽ giúp model học thêm nhiều mẫu `person` và `car` hơn `real_only`. Kết quả AP50 thật tăng từ `50.2` lên `58.6` (`+8.4`; `car` `65.4`, `person` `51.8`). Trên `results/thu1_misses.jpg`, model đã nhận được xe tải trắng ở `r011.jpg` và không còn bắt nhầm đầu xe dashcam, nhưng vẫn sót nhiều xe nhỏ ở xa và người dưới bóng cây. Quyết định: thử lọc bỏ ảnh đêm/mưa và thay đổi số lượng synthetic.
- **`thu2` (giảm xuống 100 ảnh synthetic ban ngày không mưa `night=0, rain=0`, `real=1`):** Giả thuyết là loại bỏ ảnh đêm và mưa sẽ giảm nhiễu domain. Tuy nhiên AP50 thật giảm xuống `53.9` (`car` `60.2`, `person` `47.5`) vì cắt một nửa số ảnh mô phỏng làm giảm độ đa dạng bối cảnh khi chưa có augmentation. Quyết định: giữ bộ dữ liệu sạch `thu2` làm mốc cố định để đo riêng tác động của augmentation đơn giản.
- **`thu3` (từ `thu2`, chỉ thêm augmentation đơn giản: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4`, `scale=0.5`, `translate=0.1`):** Giả thuyết là biến đổi màu sắc và tỉ lệ/dịch chuyển sẽ giúp model chống nhạy sáng và nhận diện vật nhỏ, vật ở mép ảnh tốt hơn. Kết quả bứt phá lên `65.5` AP50 thật (`+11.6` so với `thu2`; `car` `66.8`, `person` `64.3`, Recall tăng lên `58.1%`). Soát `results/thu3_batch.jpg` cho thấy ảnh sau thu phóng và biến đổi màu vẫn rõ ràng, khung box ôm sát đúng vật thể. Quyết định: tiếp tục bật augmentation nâng cao `mosaic`.
- **`thu4` (từ `thu3`, thêm augmentation nâng cao `mosaic=1.0`):** Giả thuyết là ghép 4 ảnh tạo thêm nhiều bối cảnh có vật nhỏ và bị che khuất. AP50 thật tiếp tục tăng lên `67.2` (`+1.7`; `person` đạt `69.3`, Precision đạt `84.7%`). Soát `results/thu4_batch.jpg` thấy các khung ghép `mosaic` giữ đúng tọa độ nhãn. Quyết định: thử thêm augmentation nâng cao offline (đổi phong cách màu và dán vật thể nhỏ).
- **`thu5` (từ `thu4`, thêm `offline`: `copies=1`, `apply_to="synth"`, `style="hist"`, `paste_car=3`, `paste_person=2`):** Giả thuyết là khớp histogram màu ảnh CARLA theo ảnh thật và dán thêm vật nhỏ sẽ thu hẹp thêm domain gap. Thực tế AP50 thật giảm mạnh xuống `62.2` (`-5.0`; `person` tụt từ `69.3` xuống `59.4`). Mở `results/thu5_augmented.jpg` giải thích rất rõ nguyên nhân: phép khớp histogram `hist` làm méo màu nặng (xe buýt trắng ám xanh gắt, mặt đường bị nhiễu hạt xanh đen khiến người đi bộ gần như chìm vào bóng tối) và các xe cắt dán chồng lên hông xe buýt thiếu tự nhiên; đồng thời gấp đôi số ảnh ở cùng 400 bước làm giảm một nửa số epoch huấn luyện. Quyết định: bỏ nhánh `offline` này, giữ lại bộ augmentation online hiệu quả của `thu4`.
- **`thu6` (tăng lên 200 ảnh synthetic ban ngày `night=0`, lặp ảnh thật `real=3`, `iterations=800`, giữ `aug` của `thu4`):** Giả thuyết là mở rộng lại lên 200 ảnh ban ngày (chỉ bỏ ảnh đêm) kèm tăng tỉ lệ ảnh thật và số bước train sẽ tăng độ đa dạng. Kết quả đạt `65.2` (`car` tăng lên `66.6`, Recall `58.8%`, nhưng `person` `63.7` thấp hơn `thu4` do có lẫn ảnh mưa ở độ phân giải 480). Quyết định: nâng độ phân giải lên `640` và mở khóa backbone để học chi tiết vật nhỏ tốt hơn.
- **`thu7` (từ `thu6`, nâng `imgsz=640`, mở khóa `freeze=0`, `iterations=1000`):** Giả thuyết là ảnh đầu vào lớn hơn kết hợp fine-tune toàn bộ backbone sẽ giúp tách rõ các xe và người nhỏ ở xa. Kết quả đạt mức cao nhất **`68.5` AP50 thật** (`car` `67.9`, `person` `69.0`, Recall `59.6%`, Precision `84.4%`). Soát `results/thu7_batch.jpg` cho thấy ảnh `mosaic` kết hợp tốt cảnh thật và CARLA ban ngày với box bám sát; trên `results/thu7_misses.jpg`, model đã phát hiện được hầu hết người đi bộ trên `r028.jpg` và nhiều xe tải/van hơn trên `r020.jpg` so với các lượt đầu.
- **`thu8` và `thu9` (thử kết hợp bộ lọc sạch nhất `night=0, rain=0` đủ 112 ảnh + `real=4`, `imgsz=640`, `iterations=1200`, so sánh `freeze=0` ở `thu8` và `freeze=10` ở `thu9`):** Giả thuyết là tăng trọng số ảnh thật lên 4 lần và loại hoàn toàn ảnh mưa sẽ cải thiện tiếp. Tuy nhiên kết quả cho thấy sự đánh đổi rõ rệt do lệch lớp của `real_train` (`131 car` vs `13 person`): ở `thu8`, `car` đạt kỷ lục `72.8` nhưng `person` tụt mạnh xuống `52.6` (AP50 còn `62.7`); ở `thu9`, giữ `freeze=10` giúp `person` đỡ tụt hơn (`60.8`, `car` `69.3`, AP50 `65.0`) nhưng vẫn thấp hơn `thu7`. Điều này khẳng định việc giữ đủ 200 ảnh synthetic ban ngày và tỉ lệ `real=3` như ở `thu7` là cần thiết để cân bằng cả hai lớp.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 50.2 | 59.1 | 41.3 | 50.0 | 75.6 | 85.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 48.4 | 53.1 | 43.7 | 37.5 | 92.7 | 100.0 |
| thu7 | 90+200+0 | 1000 | 640 | 0 | 68.5 | 67.9 | 69.0 | 59.6 | 84.4 | 99.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 67.2 | 65.0 | 69.3 | 52.9 | 84.7 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 65.5 | 66.8 | 64.3 | 58.1 | 81.4 | 100.0 |
| thu6 | 90+200+0 | 800 | 480 | 10 | 65.2 | 66.6 | 63.7 | 58.8 | 82.5 | 100.0 |
| thu9 | 120+112+0 | 1200 | 640 | 10 | 65.0 | 69.3 | 60.8 | 56.6 | 85.6 | 99.8 |
| thu8 | 120+112+0 | 1200 | 640 | 0 | 62.7 | 72.8 | 52.6 | 60.3 | 84.5 | 100.0 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 62.2 | 65.0 | 59.4 | 54.4 | 83.1 | 99.9 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 58.6 | 65.4 | 51.8 | 52.2 | 79.8 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.9 | 60.2 | 47.5 | 49.3 | 83.8 | 99.8 |

Cấu hình được chọn là **`thu7`** (`real=3`, `synth={"count": 200, "night": 0}`, augmentation gồm `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4`, `scale=0.5`, `translate=0.1`, `mosaic=1.0`, `imgsz=640`, `freeze=0`, `iterations=1000`). So với baseline `real_only`, **`thu7` cải thiện `+18.3` điểm AP50 trên ảnh thật** (`68.5` so với `50.2`), trong đó AP50 `car` tăng `+8.8` (`59.1 → 67.9`), AP50 `person` tăng mạnh `+27.7` (`41.3 → 69.0`), Recall tăng từ `50.0%` lên `59.6%` và Precision tăng từ `75.6%` lên `84.4%`.

Giới hạn của bằng chứng: toàn bộ 9 thử nghiệm đều được đánh giá và chọn lọc trên cùng một tập `test_real` chỉ có **24 ảnh** (`103 car`, `33 person`). Việc dùng đi dùng lại một tập kiểm định nhỏ dễ gây sai lệch chọn mẫu (*selection bias*) và có nguy cơ khớp quá mức vào đặc thù của 24 ảnh này; bên cạnh đó, tất cả các lượt đều chạy ở một `seed=0` duy nhất nên chênh lệch 1–2 điểm AP50 giữa các cấu hình top đầu (`thu7` `68.5` so với `thu4` `67.2`) có thể còn chứa nhiễu ngẫu nhiên từ thứ tự lấy mẫu ảnh synthetic và huấn luyện. Hiệu năng thực sự cần được kiểm chứng thêm trên tập ảnh độc lập hoặc qua nhiều seed khác nhau.
