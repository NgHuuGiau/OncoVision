# Hướng dẫn đặt tên và đặt vị trí model y khoa

## Nguyên tắc cốt lõi

OncoVision là **hệ thống phần mềm**, không đi kèm model ung thư. Chủ dự án tự cung cấp và chịu trách nhiệm lưu giữ checkpoint. Ứng dụng không tìm, tải, huấn luyện, đồng bộ hoặc gửi model ra dịch vụ bên ngoài. Không commit/push checkpoint, catalog riêng, báo cáo đánh giá, dữ liệu bệnh nhân hay log có thể nhận diện người bệnh.

Tất cả file model (.pt, .pth, .onnx, .pt2, .safetensors, v.v.) nằm trong `.gitignore` → **không được commit lên GitHub**. Bạn tự đặt vào thư mục trên máy của mình.

## Cấu trúc thư mục chuẩn

Tất cả model y khoa được đặt theo cấu trúc:

```
models/pretrained/cancers/<nhóm-ung-thư>/<modality>/
```

### Ví dụ:

```
models/pretrained/cancers/
├── brain/
│   ├── mri/
│   │   ├── classifier.pt
│   │   ├── detector.pt
│   │   └── volume.pt2
│   └── ct/
│       ├── classifier.pt
│       └── detector.pt
├── breast/
│   ├── mammogram/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   ├── ultrasound/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   └── mri/
│       └── volume.pt2
├── liver/
│   ├── ct/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   └── mri/
│       ├── classifier.pt
│       └── detector.pt
├── lung/
│   ├── ct/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   └── xray/
│       └── classifier.pt
├── prostate/
│   ├── mri/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   └── ct/
│       └── classifier.pt
├── stomach/
│   ├── ct/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   └── endoscopy/
│       ├── classifier.pt
│       └── detector.pt
├── cervical/
│   ├── colposcopy/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   └── pap/
│       └── classifier.pt
├── kidney/
│   ├── ct/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   └── mri/
│       └── classifier.pt
├── pancreas/
│   ├── ct/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   └── mri/
│       └── classifier.pt
├── colorectal/
│   ├── ct/
│   │   ├── classifier.pt
│   │   └── detector.pt
│   └── endoscopy/
│       ├── classifier.pt
│       └── detector.pt
└── thyroid/
    ├── ct/
    │   └── classifier.pt
    └── ultrasound/
        ├── classifier.pt
        └── detector.pt
```

## 11 nhóm ung thư được hỗ trợ

| Nhóm | Key | Modality hỗ trợ |
|------|-----|----------------|
| Não | `brain` | `mri`, `ct` |
| Vú | `breast` | `mammogram`, `ultrasound`, `mri` |
| Gan | `liver` | `ct`, `mri`, `ultrasound` |
| Phổi | `lung` | `ct`, `xray` |
| Tuyến tiền liệt | `prostate` | `mri`, `ct` |
| Dạ dày | `stomach` | `ct`, `endoscopy` |
| Cổ tử cung | `cervical` | `colposcopy`, `pap` |
| Thận | `kidney` | `ct`, `mri` |
| Tụy | `pancreas` | `ct`, `mri` |
| Đại trực tràng | `colorectal` | `ct`, `endoscopy` |
| Tuyến giáp | `thyroid` | `ultrasound`, `ct` |

## Loại model

| Loại | Tên file | Mô tả |
|------|----------|-------|
| Classifier | `classifier.pt` | Phân loại ảnh (có bệnh/không, loại u, v.v.) |
| Detector | `detector.pt` hoặc `detector.onnx` | Phát hiện vùng u, bounding box |
| Volume 3D | `volume.pt2` | Mô hình phân đoạn thể tích 3D (ct/mri) |

## Quy tắc đặt tên

- **Không tự chọn checkpoint theo tên gần giống** – không đổi tên một file chưa xác minh để ép loader nhận.
- **Không để fallback modality không rõ** – modality phải rõ ràng, thuộc allow-list trong `medical/cancer_catalog.py`.
- **Không để tên file tiếng Việt có dấu** – sử dụng tên file tiếng Anh, không dấu, viết thường, ngăn cách bằng gạch dưới nếu cần.
- **File manifest:** mỗi modality có thể có `volume.json`, `classifier.manifest.json`, `detector.manifest.json`, `classifier.source.json`, `detector.source.json`, `clinical_validation.json` đi kèm.

## Hợp đồng kỹ thuật

### Classifier (PyTorch)

Checkpoint dạng dictionary có:
- `model_state_dict`
- `class_labels` (danh sách nhãn, ví dụ: `["glioma", "meningioma", "notumor", "pituitary"]`)
- `num_classes`
- `backbone`, `head`, `image_size`, interpolation/normalization phải khớp model lúc huấn luyện.

Loader hỗ trợ các backbone đã đăng ký trong `medical/classifier.py`; checkpoint khác kiến trúc cần adapter riêng, không thể suy ra từ tên file.

### Detector

Loader dùng Ultralytics YOLO hoặc ONNX backend tương ứng. Cần xác minh task, tensor đầu vào, labels/names và preprocessing. YOLO11 tổng quát (`yolo11n/s/m/l/x.pt`) có nhãn COCO, **không phải model ung thư**, không dùng thay classifier/detector y khoa.

### Volume 3D

Cần checkpoint/manifest theo cặp basename được resolver chọn, shape/modalities/task/labels khớp loader. Việc có file `.pt2`, `.pt` hoặc JSON không chứng minh pipeline đã được admission.

## Cách hệ thống xác định ung thư và modality

Khi bạn đưa ảnh vào hệ thống, hệ thống sẽ:

1. **Nhận dạng modality** từ nội dung ảnh (CT, MRI, X-ray, Ultrasound, Endoscopy, Colposcopy, Pap, Mammogram)
2. **Xác định vùng cơ thể** từ ảnh
3. **Gợi ý nhóm ung thư** tương ứng với vùng cơ thể và modality
4. **Chạy model** phù hợp với nhóm ung thư và modality đã chọn

Bạn cũng có thể chọn thủ công nhóm ung thư và modality khi chạy lệnh:

```powershell
python entrypoints/run_medical.py analyze --image <đường_dẫn_ảnh> --patient-code <mã_bệnh_nhân> --target <nhóm> --modality <modality>
```

Ví dụ:
```powershell
python entrypoints/run_medical.py analyze --image E:\data\brain\image.jpg --patient-code BN001 --target brain --modality mri
```

Hoặc kiểm tra ảnh trước khi phân tích:
```powershell
python entrypoints/run_medical.py validate-image --image E:\data\brain\image.jpg
```

## Catalog riêng tư

Catalog dùng để xác định model nào được registry xem xét; nó **không phải downloader**. File `models/model_catalog.json` là catalog dùng chung. Để không đưa thông tin model riêng vào Git, tạo cục bộ `models/model_catalog.local.json` và đặt `ONCOVISION_MODEL_CATALOG`:

```powershell
$env:ONCOVISION_MODEL_CATALOG = 'models/model_catalog.local.json'
```

Local catalog phải cùng schema mà `validate_model_catalog_entry()` kiểm tra: `target`, `kind`, `modality`, `repo`, `file`, `sha256`, `license`, `license_evidence`, `labels`, và `evaluation`.

Sau khi tự xác minh nguồn, quyền sử dụng, hash, kiến trúc, nhãn, modality, preprocessing và đánh giá độc lập, chủ dự án mới tự tạo entry local. Chạy `python entrypoints/run_doctor.py --skip-camera-check` để kiểm tra.

## Cảnh báo quan trọng

- **Không nạp checkpoint không rõ nguồn gốc:** một số định dạng PyTorch có thể thực thi nội dung không an toàn khi deserialize. Chỉ chạy doctor/probe với artifact do chủ dự án tin cậy.
- **Hash và việc nạp thành công không chứng minh model phù hợp y khoa:** cần đánh giá độc lập và phê duyệt pháp lý trước khi sử dụng lâm sàng.
- **YOLO11 tổng quát không phải model ung thư:** các file `yolo11n/s/m/l/x.pt` là model đối tượng tổng quát, không dùng làm model ung thư.
- **Model ảnh 2D đơn lẻ KHÔNG đủ cơ sở để chẩn đoán MRI đa chuỗi** (T1, T2, FLAIR, T1 tiêm thuốc tương hợp, v.v.). Kết quả chỉ mang tính tham khảo préliminer.
- **Bác sĩ chẩn đoán hình ảnh cần đọc lại toàn bộ phim và kết hợp lâm sàng để kết luận chẩn đoán xác định.**

## Lệnh quản lý model

```powershell
# Kiểm tra trạng thái hệ thống và model
python entrypoints/run_medical.py status

# Kiểm tra ảnh trước khi phân tích (nhận dạng modality, vùng cơ thể)
python entrypoints/run_medical.py validate-image --image <đường_dẫn>

# Phân tích ảnh y khoa
python entrypoints/run_medical.py analyze --image <đường_dẫn> --patient-code <mã> --target <nhóm> --modality <modality>

# Kiểm tra model catalog
python entrypoints/run_doctor.py --skip-camera-check
```

## Liên quan

- [`models/README.md`](README.md) – Modellocal và quyền riêng tư
- [`docs/SYSTEM_ARCHITECTURE.md`](../docs/SYSTEM_ARCHITECTURE.md) – Kiến trúc hệ thống
- [`docs/docker_deployment.md`](../docs/docker_deployment.md) – Triển khai Docker
- [`medical/cancer_catalog.py`] – Danh mục ung thư và modality được hỗ trợ
- [`medical/cancer_model_registry.py`] – Registry model và hợp đồng kỹ thuật