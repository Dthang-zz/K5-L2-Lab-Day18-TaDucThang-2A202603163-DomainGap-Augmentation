# Báo cáo Day 18

Mã số: 2A202603163
Link fork GitHub: https://github.com/Dthang-zz/K5-L2-Lab-Day18-TaDucThang-2A202603163-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, GPU NVIDIA GeForce RTX 3050 Laptop (CUDA)

## 1. Dữ liệu và rà nhãn

| Tập                 | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
| ------------------- | --: | -----: | ---------: | ----: | ---: | --: |
| test_real (24 ảnh)  | 101 |     21 |        119 |     0 |    3 |  24 |
| real_train (30 ảnh) | 132 |     13 |        142 |     1 |    2 |  34 |

Lỗi phổ biến nhất của nhãn YOLO26x là gán đầu xe của chính xe quay (dải box rộng khoảng 260×30 px ở đáy ảnh) thành `car`, gặp ở 16/30 ảnh train như r053, r056, r061; 28/34 box xóa ở tập train đến từ lỗi này. Lỗi thứ hai là gán người đang đi xe đạp thành `person`, ví dụ r034 và r031, các box này đã xóa. Model cũng bỏ sót vài ô tô nhỏ ở xa hoặc sát mép ảnh, tôi thêm box ở r012, r030 và r033. Trường hợp khó quyết định là r029: người đứng cạnh xe đạp trên vỉa hè, khó biết đang dắt hay đang đi xe; tôi coi là người đi xe nên bỏ. Các ô tô chỉ rộng khoảng 10–12 px ở r019, r028 cũng khó vì sát ngưỡng 12×12, tôi giữ khi vẫn nhận ra hình xe.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 58.2

| Baseline   | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
| ---------- | --------: | ------------------: | ---------------------: | ---------: |
| real_only  |      39.4 |                64.0 |                   14.8 |       88.5 |
| synth_only |      41.8 |                52.0 |                   31.6 |      100.0 |

`synth_only` đạt 100 AP50 trên ảnh mô phỏng nhưng chỉ 41.8 trên ảnh thật, nên gap là 58.2 điểm. Trong `results/synth_only_misses.jpg`, ảnh r028 bị bỏ sót gần hết dãy ô tô nhỏ đỗ bên trái đường và một người đi bộ; r020 cũng sót các xe nhỏ ở xa. Model còn dự đoán nhầm đầu xe ở đáy ảnh thành `car`. Khác biệt chính: ảnh thật quay từ dashcam, có nắp capo, vệt bẩn và lóa kính chắn gió, nhiều xe nhỏ đỗ dày đặc; ảnh mô phỏng sạch, vật thể ít và rõ, nhiều cảnh đêm, mưa, sương. `real_only` thì yếu ở `person` (14.8) vì 30 ảnh thật chỉ có 13 người.

## 3. Quá trình thử nghiệm

| Lượt | Thay đổi so với lượt trước         | Ảnh train  | AP50 thật |  car | person |
| ---- | ---------------------------------- | ---------- | --------: | ---: | -----: |
| thu1 | real_only + 200 synth              | 30+200     |      51.7 | 70.6 |   32.8 |
| thu2 | giảm còn 100 synth                 | 30+100     |      48.8 | 70.3 |   27.3 |
| thu3 | thu1 + `fliplr` 0.5                | 30+200     |      52.5 | 74.7 |   30.4 |
| thu4 | thu3 + HSV (h 0.015, s 0.5, v 0.4) | 30+200     |      53.4 | 70.2 |   36.6 |
| thu5 | thu4 + `mosaic` 1.0                | 30+200     |      56.1 | 70.6 |   41.7 |
| thu6 | thu4 + 1 bản sao synth style `fda` | 30+200+200 |      56.1 | 75.6 |   36.6 |
| thu7 | thu5 + bản sao `fda` (kết hợp)     | 30+200+200 |      59.4 | 71.6 |   47.3 |
| thu8 | thu7 + `paste_person` 2            | 30+200+200 |      59.8 | 70.5 |   49.0 |

Ảnh mô phỏng được chọn ngẫu nhiên theo seed 0 từ đủ 448 ảnh, không lọc đêm, mưa, sương. Giả thuyết đầu là thêm synth sẽ bù số mẫu `person`: thu1 (200 ảnh) tăng 12.3 điểm so với real_only, còn thu2 (100 ảnh) chỉ tăng 9.4, nên giữ 200 ảnh. Augmentation đơn giản tăng nhỏ: lật ngang (thu3) +0.8, đổi màu HSV (thu4) +0.9 và giúp `person`, nên giữ cả hai. Hai hướng nâng cao đều tăng khoảng 2.7 điểm: mosaic (thu5) chủ yếu tăng `person`, FDA (thu6) tăng `car`. Vì chúng cải thiện hai lớp khác nhau nên tôi kết hợp ở thu7 và được 59.4. Lớp `person` vẫn yếu nên thu8 dán thêm người từ simulator, tăng thêm 0.4 điểm.

Soát ảnh sau biến đổi: trong `results/thu5_batch.jpg`, mosaic ghép 4 ảnh, box `person` và `car` vẫn bám đúng vật, nhưng có người bị cắt ở mép ô ghép (train-s-04-0058) và xe ở xa chỉ còn vài pixel. Trong `results/thu8_augmented.jpg`, FDA đổi màu ảnh synth gần ảnh thật hơn nhưng tạo mảng màu loang và lóa mạnh ở ảnh đêm; người được dán đứng đúng mặt đường nhưng sáng hơn bối cảnh đêm nên hơi lộ.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật |  car | person | Recall | Precision | AP50 synth |
| ---------- | -------------- | ---: | ----: | -----: | --------: | ---: | -----: | -----: | --------: | ---------: |
| synth_only | 0+448+0        |  400 |   480 |     10 |      41.8 | 52.0 |   31.6 |   36.9 |      81.8 |      100.0 |
| real_only  | 30+0+0         |  400 |   480 |     10 |      39.4 | 64.0 |   14.8 |   52.5 |      71.9 |       88.5 |
| thu8       | 30+200+200     |  400 |   480 |     10 |      59.8 | 70.5 |   49.0 |   59.0 |      77.4 |      100.0 |
| thu7       | 30+200+200     |  400 |   480 |     10 |      59.4 | 71.6 |   47.3 |   57.4 |      76.1 |      100.0 |
| thu5       | 30+200+0       |  400 |   480 |     10 |      56.1 | 70.6 |   41.7 |   62.3 |      74.5 |      100.0 |
| thu6       | 30+200+200     |  400 |   480 |     10 |      56.1 | 75.6 |   36.6 |   63.1 |      75.5 |      100.0 |
| thu4       | 30+200+0       |  400 |   480 |     10 |      53.4 | 70.2 |   36.6 |   59.0 |      72.0 |      100.0 |
| thu3       | 30+200+0       |  400 |   480 |     10 |      52.5 | 74.7 |   30.4 |   57.4 |      80.5 |       99.8 |
| thu1       | 30+200+0       |  400 |   480 |     10 |      51.7 | 70.6 |   32.8 |   57.4 |      72.9 |      100.0 |
| thu2       | 30+100+0       |  400 |   480 |     10 |      48.8 | 70.3 |   27.3 |   61.5 |      76.5 |       99.8 |

Cấu hình đã chọn: **thu8**, AP50 trên 24 ảnh thật là 59.8, cao hơn real_only 20.4 điểm (39.4 → 59.8); `person` tăng từ 14.8 lên 49.0. Phần lớn mức tăng đến từ việc trộn 200 ảnh synth (+12.3), sau đó augmentation cộng thêm 7.7 (lật và màu +1.7, mosaic kết hợp FDA +6.0). Giới hạn: cả 10 lượt được so và chọn trên cùng 24 ảnh test (chỉ 21 người), mỗi lượt chạy một seed, nên chênh lệch nhỏ như thu8 so với thu7 (0.4 điểm) hay thu3 so với thu1 (0.8 điểm) có thể chỉ do ngẫu nhiên, và cấu hình chọn có thể đã khớp riêng với tập này. Cần tập chấm riêng hoặc chạy thêm seed để khẳng định.
