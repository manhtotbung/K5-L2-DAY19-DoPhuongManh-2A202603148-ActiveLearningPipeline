# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ nguyên xuyên suốt từ `baseline`, `round0`, `round1` đến `round2` cùng cấu hình chuẩn 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`, `seed=19`, `ultralytics==8.4.215`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): Bộ test cố định gồm **30 ảnh** (10 ảnh mỗi đoạn `R04`, `R05`, `R06`; trong đó có 4 ảnh không có vật đạt ngưỡng 16 px là `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`), tổng cộng **103 box** gồm:
  - `car`: **81** box (78,6%)
  - `truck`: **11** box (10,7%)
  - `pedestrian`: **11** box (10,7%)
  - Mã SHA-256 đã chốt trước mọi lượt đo/train (`labels/test.sha256`): `761faa7abac2e4740506be722f60f95c46a47e86efc4db5dfa0b3a1070260c85`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng lệnh phân tầng đều theo đoạn ghi `python tools/al.py init --seed 42`, chọn đúng 20 ảnh phân bổ đồng đều trên toàn bộ **7 đoạn ghi của tập pool** (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2), đảm bảo hai ảnh cùng đoạn ghi cách nhau tối thiểu 3 giây. Cách chọn này không chọn lọc thiên lệch trước, giúp mô hình vòng đầu bao phủ đủ mọi bối cảnh ánh sáng/đường phố (nắng gắt, bóng râm, giao lộ, ngoại ô), có sẵn cả 3 lớp mục tiêu (`34 car`, `5 truck`, `5 pedestrian` = 44 box) cùng 4 ảnh đường trống (`d19_039.jpg`, `d19_155.jpg`, `d19_195.jpg`, `d19_278.jpg`) làm mẫu âm giúp giảm nhận nhầm nền/nắp capo, đồng thời tạo mốc so sánh khách quan với cách chọn ảnh theo độ bất định ở vòng 1 và vòng 2.
- **Quy ước tôi tự thêm khi gán nhãn** (áp dụng thống nhất cho cả `test` và mọi vòng `train`):
  1. **Xe motorhome / RV cỡ lớn (Class C camper dựng trên khung xe tải/van có khoang thùng vuông cao hơn cabin):** gán nhãn `truck` (ví dụ 2 xe RV đỗ ven đường trong `d19_272.jpg`).
  2. **Xe pickup tiêu chuẩn có giá chở thang rỗng (ladder rack) kéo theo rơ-moóc:** gán `car` theo đúng quy tắc pickup, khung box ôm luôn thanh giá nóc gắn cố định trên thùng nhưng dừng sát cản sau, tuyệt đối không gộp rơ-moóc kéo phía sau (`d19_037.jpg`, `d19_220.jpg`).
  3. **Rơ-moóc lưới chở đồ che gần hết xe kéo phía trước:** không gán rơ-moóc; chỉ gán xe kéo nếu thấy đủ hình dạng để phân biệt `car`/`truck` và cao >= 16 px. Ở chuỗi `d19_007.jpg`, `d19_047.jpg`, `d19_060.jpg`, `d19_119.jpg`, `d19_167.jpg`, `d19_229.jpg`, `d19_286.jpg`, phần xe kéo bị che sau khung lưới dày không xác định được lớp nên bỏ qua nhất quán.
  4. **Ảnh phản chiếu xe trên cửa kính tòa nhà mặt đường** (mép phải `d19_170.jpg`) và **vệt lóa ống kính (lens flare)** (`d19_247.jpg`, `d19_278.jpg`, `d19_133.jpg`): bỏ theo cùng nguyên tắc bóng phản chiếu.
  5. **Vật bị cắt sát mép ảnh sau cột đèn không phân biệt được là xe buýt hay xe tải** (mép trái `d19_272.jpg`): bỏ theo quy tắc bị che gần hết.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.627 | 0.806 | 0.767 | 0.786 | 0.890 | 0.342 | 0.649 |
| round0 | 20 | 0.660 | 0.837 | 0.796 | 0.816 | 0.922 | 0.479 | 0.578 |
| round1 | 35 | 0.747 | 0.856 | 0.806 | 0.830 | 0.922 | 0.620 | 0.700 |
| round2 | 50 | 0.783 | 0.817 | 0.825 | 0.821 | 0.924 | 0.678 | 0.748 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 44 / 16 / 1 / 11 / 13 | `d19_177.jpg` (độ bất định 0,8972): dãy xe đỗ chồng lên nhau khiến model vòng 0 gộp 2 xe sát nhau vào một box và bỏ sót người đi bộ trong bóng râm cây bên phải. `d19_286.jpg` (0,8151) & `d19_060.jpg` (0,8005): rơ-moóc khung lưới đen che xe kéo làm model phát ra hai box chồng lấn `car`/`truck` hoặc gộp nhầm pickup trắng với xe tải thùng phía sau. `d19_086.jpg` (0,7931): xe tải thùng cắt cabin bị nhận nhầm là `car`, đồng thời model ghép nhầm xe Prius với tòa nhà trắng sau lưng thành box `truck` thừa. `d19_085.jpg` (0,7782): xe SUV bị người đi bộ cắt ngang khiến model tách thành 3 box chồng lấn. |
| round2 | 15 / 15 | 26 / 8 / 2 / 7 / 3 | `d19_088.jpg` (độ bất định 0,8392): giao lộ có nhiều xe nhỏ sát ngưỡng 16 px; model bỏ sót đầu kéo trắng và người đi bộ đứng cạnh cột đèn trong khi kéo dư box cho một xe nhỏ < 16 px. `d19_133.jpg` (0,7096): ngược nắng gắt kèm đốm lóa ống kính làm model bỏ sót hẳn chiếc xe tải thùng tối màu lớn (`h=55 px`). `d19_093.jpg` (0,6191): model đã biết bỏ qua xe buýt nhưng lại ghép mảng tường nhà xám phía trên SUV mép trái thành box `truck` thừa. `d19_019.jpg` (0,5119) & `d19_008.jpg` (0,5003): xe van chở hàng thân kín kéo rơ-moóc hoặc nằm lẫn giữa giao lộ đông bị gán nhầm sang `car`, và `d19_008.jpg` bỏ sót người đi bộ băng qua đường giữa hai xe. Hai ảnh `d19_057.jpg`, `d19_061.jpg` (0,5000, 0 box) là đường trống không có vật >= 16 px. |

Ghi chú về chất lượng pre-label qua hai vòng: tỷ lệ box giữ nguyên tăng từ **59,5%** ở vòng 1 (44/74 box pre-label, phải xóa 13 box thừa) lên **66,7%** ở vòng 2 (26/39 box pre-label, chỉ còn phải xóa 3 box thừa). Tổng tập train sau `round2` gồm **50 ảnh** với **159 box** (`129 car`, `16 truck`, `14 pedestrian`).

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - `mAP50` tăng liên tục qua cả 3 lần huấn luyện: `0.627` (`baseline`) -> `0.660` (`round0`, +0,033) -> `0.747` (`round1`, +0,120) -> **`0.783`** (`round2`, **+0,156** so với baseline).
  - So sánh chi tiết theo từng lớp giữa `baseline` và `round2`:
    - `car`: AP50 tăng từ `0.890` lên **`0.924`** (+0,034), Recall tăng mạnh từ `0.827` (67/81) lên `0.914` (74/81), FN giảm một nửa từ 14 xuống 7.
    - `truck`: AP50 tăng từ `0.342` lên **`0.678`** (**+0,336**, gần gấp đôi), Precision tăng từ `0.400` lên `0.600` nhờ số FP giảm mạnh từ 9 xuống 4 (model học được quy ước gán pickup sang `car`, bỏ xe buýt và bỏ rơ-moóc).
    - `pedestrian`: giảm nhẹ ở `round0` (`0.649` -> `0.578`) do vòng 0 chỉ có 5 box người đi bộ nên đầu phát hiện bị quên đặc trưng trước khi phục hồi mạnh ở `round1` (`0.700`, thêm 7 box người đi bộ) và đạt **`0.748`** ở `round2` (+0,099 so với baseline, Precision tăng từ `0.750` lên `0.833`, FP giảm từ 2 xuống 1).
  - Precision chung ở ngưỡng `conf >= 0.25` đạt đỉnh ở `round1` (`0.856`, F1 `0.830`) rồi giảm nhẹ về `0.817` ở `round2` (F1 `0.821`) do `car` FP tăng từ 11 lên 14 và `truck` FP tăng từ 2 lên 4 (xuất hiện thêm một vài dự đoán tự tin thấp quanh ngưỡng 0,25–0,46 ở các xe sát ngưỡng 16 px và xe RV/van), trong khi thứ hạng độ tin cậy toàn cục (đo bằng `mAP50` ở mọi ngưỡng) và `Recall` (`0.806` -> `0.825`) đều tiếp tục tăng rõ rệt.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` (+0,336 AP50, từ `0.342` lên `0.678`). Nguyên nhân là khoảng cách định nghĩa (domain/guideline gap) giữa COCO và bài lab lớn nhất ở lớp `truck`: COCO mặc định gán nhiều pickup, xe buýt mờ và cả rơ-moóc vào `truck` (tạo 9 FP ở baseline). Khi được huấn luyện với 16 box `truck` chuẩn và nhiều mẫu âm pickup/rơ-moóc/xe buýt, model nhanh chóng loại bỏ phần lớn lỗi nhận nhầm này.
  - **Kém nhất:** Xét theo AP50, `truck` vẫn là lớp thấp nhất (`0.678` so với `0.748` của `pedestrian` và `0.924` của `car`); xét theo Recall ở ngưỡng 0,25, `pedestrian` thấp nhất (`0.455`, chỉ đúng 5/11, còn 6 FN). Nguyên nhân chung là sự mất cân bằng dữ liệu cực mạnh trong 50 ảnh train (`truck` chỉ có 16 box = 10,1%, `pedestrian` chỉ có 14 box = 8,8% so với 129 box `car` = 81,1%), đồng thời `truck` có hình dạng đa dạng (van kín, box truck, đầu kéo, RV) dễ lẫn với `car`, còn `pedestrian` nhỏ, mảnh và hay bị che khuất sau xe hoặc bóng râm.
- **Lỗi theo ID ảnh** (đối chiếu `results/round2/test_predictions.csv`, `results/round2/preview.jpg` và `labels/test.xml` ở ngưỡng `conf >= 0.25`, IoU 0,50):
  - **Ví dụ bỏ sót (FN):**
    1. `d19_042.jpg` (`pedestrian` FN, GT `[368.7, 132.7, 379.9, 165.1]`, `h=32,4 px`, không có dự đoán `pedestrian` nào >= 0,25): Người đi bộ mặc đồ sẫm đứng dưới bóng cây đậm cạnh biển báo STOP bị chìm vào nền tối; kết hợp với số mẫu người đi bộ trong bóng râm ở tập train còn ít (14 box tổng cộng) nên độ tin cậy không vượt ngưỡng 0,25.
    2. `d19_253.jpg` (`pedestrian` FN, GT `[258.9, 146.7, 265.8, 173.0]`, `h=26,3 px`, dự đoán gần nhất chỉ đạt IoU 0,20): Trong cụm 3 người đi bộ đứng sát nhau trên vỉa hè (thấy rõ ở ô góc dưới phải của `preview.jpg`), người ở giữa có chiều rộng chỉ `6,9 px` và đứng liền kề người bên cạnh nên bị dự đoán của người kế bên nuốt mất qua NMS/chập đặc trưng ở độ phân giải đầu ra.
    3. `d19_024.jpg` (`truck` FN, GT `[39.5, 146.2, 83.1, 173.2]`, `h=27,0 px`): Chiếc van chở hàng trắng thân kín không cửa kính bên được định vị cực sát (`IoU = 0,96`) nhưng bị phân loại nhầm thành `car` (`conf = 0,781`, xem ô góc trên trái của `preview.jpg`), do hình dáng đầu xe và kích thước của cargo van rất giống minivan chở người trong khi số mẫu cargo van trong tập train mới chỉ đếm trên đầu ngón tay.
  - **Ví dụ nhận nhầm (FP):**
    1. `d19_253.jpg` (`pedestrian` FP duy nhất của `round2`, dự đoán `conf = 0,709`, `[440.7, 123.8, 465.5, 180.5]`): Model nhận nhầm người đang ngồi đạp xe đạp ở mép phải ảnh là `pedestrian` (thấy rõ box đỏ ở góc phải ô `d19_253.jpg` trong `preview.jpg`). Giả thuyết: backbone bị đóng băng (`freeze=23`) kế thừa đặc trưng `person` từ COCO vốn không tách người đạp xe khỏi người đi bộ, và trong 50 ảnh train gần như không có mẫu âm người đạp xe để đầu phát hiện học cách loại trừ.
    2. `d19_184.jpg` (`truck` FP, dự đoán `conf = 0,521`, `[0.2, 131.7, 24.8, 171.9]`): Model nhận nhầm phần đuôi của chiếc xe buýt/shuttle trắng bị cắt ở mép trái ảnh là `truck` (ô góc dưới trái của `preview.jpg`). Do xe bị cắt mất dãy cửa kính thân dài và tập train chỉ có 2 ảnh chứa xe buýt (`d19_156.jpg`, `d19_093.jpg`), mảng thân trắng vuông cao bị model đồng nhất với xe tải thùng.
    3. `d19_037.jpg` (`truck` FP, dự đoán `conf = 0,466`, `[163.5, 127.4, 401.4, 215.2]`, `IoU = 0,82` với GT `car`): Chiếc pickup trắng lớn có giá chở thang được model dự đoán đúng `car` nhưng vẫn phát sinh thêm box `truck` trùng vị trí, cho thấy ranh giới thị giác giữa pickup thùng hở có giá nóc với xe tải chuyên dụng vẫn còn gây phân vân khi chỉ mới có 16 mẫu `truck`.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - **Phân bố theo đoạn ghi:** Vòng 0 trải đều 2–3 ảnh cho tất cả 7 đoạn ghi (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`, `R10`). Ngược lại, vòng 1 và vòng 2 tập trung mạnh vào các đoạn ghi nhiều giao lộ phức tạp và vật khó: vòng 1 chọn tới 6/15 ảnh ở `R07` (đoạn có rơ-moóc khung lưới và xe tải thùng che khuất) và 3 ảnh mỗi đoạn `R03`, `R08`, bỏ qua hẳn `R02` và `R09`; vòng 2 tiếp tục tập trung ở `R08` (5 ảnh), `R03` (4 ảnh) và bổ sung các cảnh ngược nắng/giao lộ đông từ `R01`, `R07`, `R09`.
  - **Mật độ và độ khó vật thể:** Vòng 0 chỉ đạt trung bình **2,20 box/ảnh** (44 box / 20 ảnh), nhiều khung đường thoáng dễ đoán. Vòng 1 tăng vọt lên **4,80 box/ảnh** (72 box / 15 ảnh, 0 ảnh trống), tập trung dày đặc các ca khó như xe đỗ chồng lớp, xe bị người/cột cắt đôi, pickup có giá nóc, xe tải bị che và rơ-moóc lưới, mang lại bước nhảy mAP50 lớn nhất (`+0,087`). Đến vòng 2, độ bất định đỉnh giảm từ `0,8972` xuống `0,8392`, mật độ trở về **2,87 box/ảnh** (43 box / 15 ảnh, gồm 2 ảnh trống `d19_057.jpg`, `d19_061.jpg` do cơ chế chọn tối đa 2 ảnh 0-box điểm 0,5) với các ca biên tinh vi hơn (ngược sáng gắt `d19_133.jpg`, xe van kín kéo rơ-moóc `d19_019.jpg`, xe nhỏ sát ngưỡng 16 px `d19_088.jpg`, `d19_207.jpg`).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Cỡ mẫu lớp hiếm cực nhỏ: toàn bộ 30 ảnh test chỉ có đúng **11 box `truck`** và **11 box `pedestrian`** (so với 81 `car`). Chỉ cần dự đoán đúng hoặc sai lệch **1 box** ở `truck` hay `pedestrian` đã làm Recall lớp đó biến động tới **9,1 điểm %** và kéo `mAP50` (trung bình không trọng số của 3 lớp) dao động mạnh. Vì vậy, những chênh lệch nhỏ 1–2 điểm % giữa các vòng có thể chứa nhiễu thống kê cao.
  - Thiếu đa dạng miền dữ liệu: 30 ảnh chỉ trích từ 3 đoạn ghi ban ngày trời quang/râm nhẹ (`R04`, `R05`, `R06`) trên cùng một cụm đường và cùng góc camera; nhiều ảnh trong cùng đoạn ghi có chung bối cảnh hoặc loại xe lặp lại (ví dụ pickup kéo rơ-moóc xuất hiện ở cả `d19_037.jpg` và `d19_220.jpg`). Do đó, `mAP50 = 0,783` không đảm bảo model sẽ khái quát tốt sang điều kiện ban đêm, trời mưa, sương mù hay góc camera khác.
  - Ngoài ra, ngưỡng chiều cao cứng `16 px` khiến một vài xe biên (`14–17 px`, như `d19_145.jpg`, `d19_266.jpg`) dễ gây FP/FN ở ngưỡng `conf >= 0,25` dù model định vị đúng xe thật.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Vòng dừng:** Tôi dừng sau khi hoàn tất trọn vẹn **vòng 2 (`round2`, 50 ảnh train)** theo đúng mốc chuẩn của bài lab và giữ nguyên `selections/round3.txt` cùng `prelabels/round3.xml` do vòng 2 sinh ra để có thể mở rộng tiếp. Lý do dừng: mAP50 đã tăng ổn định +0,156 so với baseline (`0.627` -> `0.783`), nhưng biên độ cải thiện đang bắt đầu chậm lại (+0,087 ở vòng 1 giảm còn +0,036 ở vòng 2) và độ bất định top-15 của pool đã giảm sâu (phần dưới danh sách vòng 2 chỉ còn ~0,43, chạm giới hạn của `freeze=23` trên 50 ảnh).
  - **Nếu có thêm hai giờ, tôi sẽ làm:**
    1. Thực hiện tiếp **vòng 3** (15 ảnh đã được gợi ý trong `selections/round3.txt`), đồng thời ưu tiên kiểm tra sâu các khung hình có `pedestrian` bị che khuất/trong bóng râm, người đi xe đạp (mẫu âm cứng), xe buýt cắt mép và xe van chở hàng kín để bù trực tiếp cho hai lớp hiếm `truck` và `pedestrian`.
    2. Bổ sung **class-balanced sampling** (hoặc tăng trọng số bất định cho các ảnh có dự đoán `truck`/`pedestrian`) thay vì chỉ tính trung bình top-3 bất định không phân biệt lớp, vì lớp `car` chiếm >80% box nên dễ chi phối điểm bất định của toàn ảnh.
    3. Thử nghiệm riêng (trên nhánh thí nghiệm tách biệt, không dùng điểm test để tinh chỉnh trực tiếp mà chia k-fold trên tập train) việc mở đóng băng một phần neck (`freeze < 23`) hoặc dùng `yolo26s.pt` khi số ảnh đã duyệt vượt 65–80 ảnh, nhằm cải thiện khả năng tách người đứng sát nhau (`d19_253.jpg`) và phân biệt chi tiết thân kính của cargo van vs minivan (`d19_024.jpg`).
