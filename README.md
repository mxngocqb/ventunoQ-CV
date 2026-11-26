# Chạy trên Arduino VENTUNO Q (NPU Hexagon v75)

```bash
sudo apt install -y qairt-libs qairt-dsp-binaries qairt-tools build-essential python3-numpy python3-pil
# models/ đã có sẵn 5 model, c/include/ đã có header QNN: không cần tải thêm gì
cd c && make                       # C: QNN C API (qnn.h), ảnh bằng stb_image (image.h)
./classify  ../images/000000000785.jpg
./detect    ../images/000000039769.jpg
./depth     ../images/000000000785.jpg   # → depth.png
./segment   ../images/000000000785.jpg   # → segment.png
./vit       ../images/000000039769.jpg   # MobileViT-S, cần models/mobilevit_w8a8.dlc
cd ../python                       # Python: tiền/hậu xử lý bằng numpy, NPU qua qnn-net-run
python3 classify.py ../images/000000000785.jpg
```

| | C (trung vị 50 lần graphExecute, burst) | Python (cả lệnh, gồm nạp model) |
|---|---|---|
| phân loại · MobileNet-V3 | 0,562 ms | ~1,2 s |
| phát hiện · YOLO26n | 2,673 ms | ~2,2 s |
| độ sâu · MiDaS | 1,380 ms | ~1,3 s |
| phân vùng · DeepLabV3+ | 4,873 ms | ~1,9 s |
| phân loại · MobileViT-S (ViT) | 3,107 ms | ~2 s |

Đo ngày 26/11/2026, QAIRT 2.49 trên board (DLC compile bằng QAIRT 2.51 vẫn chạy được).

`models/` chứa sẵn: 3 model W8A8 DLC của AI Hub Models v0.67.0, DLC YOLO26n của buổi 5, và `models/mobilevit_w8a8.dlc` là kết quả mục 3 của notebook `05_vit_mobilevit/mobilevit_colab.ipynb`: tải về bằng `cj.get_target_model().download("mobilevit_w8a8.dlc")` (job compile cho Arduino VENTUNO Q) rồi chép vào `models/`.
