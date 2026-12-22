# Model local và quyền riêng tư

## Nguyên tắc dự án

OncoVision là **hệ thống phần mềm**; chủ dự án tự cung cấp và chịu trách nhiệm lưu giữ checkpoint. Ứng dụng không tìm, tải, huấn luyện, đồng bộ hoặc gửi model ra dịch vụ bên ngoài. Không commit/push checkpoint, catalog riêng, báo cáo đánh giá, dữ liệu bệnh nhân hay log có thể nhận diện người bệnh.

`.gitignore` loại artifact model khỏi Git; `.dockerignore` loại artifact và catalog riêng khỏi build image. Compose mount `models/` read-only vào `/app/models`; mount giúp container sử dụng file đã có trên máy nhưng không sao chép chúng vào image. Chỉ đưa vào thư mục được Docker chia sẻ nếu chủ dự án cho phép Docker Desktop/Linux Docker đọc được.

## Phân biệt trạng thái

| Trạng thái | Ý nghĩa | Điều không chứng minh |
|---|---|---|
| Có file | Artifact tồn tại ở ổ local | File hợp lệ, đúng kiến trúc/nhãn hoặc model thật |
| Đã kiểm hash | Byte hiện tại khớp SHA-256 khai báo | Nguồn gốc, license, chất lượng hoặc độ chính xác |
| Runtime probe đạt | Checkpoint nạp và chạy được probe kỹ thuật | Độ chính xác y khoa hoặc hiệu lực lâm sàng |
| Được đánh giá độc lập | Có báo cáo đánh giá đúng target/modality, tách theo bệnh nhân | Phê duyệt pháp lý hoặc readiness tại mọi bệnh viện |
| Được kiểm định/phê duyệt lâm sàng | Có bằng chứng độc lập và thẩm quyền phù hợp | Không được suy ra chỉ từ test code hoặc doctor |

Không gộp các trạng thái này thành nhãn “model hoạt động”. Hash và việc nạp thành công không chứng minh model phù hợp y khoa.

## YOLO11 có trong checkout local

Năm file sau có trong `models/pretrained/` của máy đang được kiểm tra:

| Tên file | Phân loại |
|---|---|
| `yolo11n.pt` | YOLO11 tổng quát, bản nhỏ nhất |
| `yolo11s.pt` | YOLO11 tổng quát |
| `yolo11m.pt` | YOLO11 tổng quát |
| `yolo11l.pt` | YOLO11 tổng quát |
| `yolo11x.pt` | YOLO11 tổng quát, bản lớn nhất |

Đây là các checkpoint tổng quát để kiểm tra/nhận diện đối tượng; **không phải model ung thư** và không được dùng thay classifier/detector y khoa. Chúng là file local bị ignore, không được đóng gói vào Git hoặc Docker image. Runtime chỉ tìm file đã có tại đường dẫn local; không tự tải nếu thiếu.

## Vị trí model y khoa do chủ dự án cung cấp

```text
models/pretrained/cancers/<target>/<modality>/
├── classifier.pt
├── detector.pt                 # hoặc detector.onnx khi backend tương ứng được cài
├── volume.pt2                  # tùy pipeline và manifest được hỗ trợ
└── volume.json
```

Tên file/thư mục theo hợp đồng của registry trong `medical/cancer_model_registry.py`; target/modality phải thuộc allow-list trong `medical/cancer_catalog.py`. Không tự chọn checkpoint theo tên gần giống, không để fallback modality không rõ và không đổi tên một file chưa xác minh để ép loader nhận.

### Hợp đồng kỹ thuật

- **Classifier PyTorch:** checkpoint dạng dictionary có `model_state_dict`, `class_labels`, `num_classes`; `backbone`, `head`, `image_size`, interpolation/normalization phải khớp model lúc huấn luyện. Loader hỗ trợ các backbone đã đăng ký trong `medical/classifier.py`; checkpoint khác kiến trúc cần adapter riêng, không thể suy ra từ tên file.
- **Detector:** loader dùng Ultralytics YOLO hoặc ONNX backend tương ứng. Cần xác minh task, tensor đầu vào, labels/names và preprocessing; YOLO11 tổng quát thường có nhãn COCO và không thỏa hợp đồng detector ung thư.
- **Volume 3D:** cần checkpoint/manifest theo cặp basename được resolver chọn, shape/modalities/task/labels khớp loader. Việc có file `.pt2`, `.pt` hoặc JSON không chứng minh pipeline đã được admission.
- **Đầu vào:** modality/target phải được chỉ rõ hoặc xác định tin cậy; đường inference có thể nhận định dạng ảnh khác nhau nhưng định dạng file không xác định được preprocessing model. Phải kiểm thử preprocessing theo model card/config gốc.

Không nạp checkpoint không rõ nguồn gốc: một số định dạng PyTorch có thể thực thi nội dung không an toàn khi deserialize. Chỉ chạy doctor/probe với artifact do chủ dự án tin cậy và trên môi trường được phép.

## Catalog riêng tư

Catalog dùng để xác định model nào được registry xem xét; nó **không phải downloader**. File `models/model_catalog.json` trong source là catalog dùng chung, hiện có `entries: []`. Để không đưa thông tin model riêng vào file được theo dõi bởi Git, tạo cục bộ `models/model_catalog.local.json` và đặt `ONCOVISION_MODEL_CATALOG`:

```powershell
# Chạy ứng dụng Python trực tiếp trong PowerShell
$env:ONCOVISION_MODEL_CATALOG = 'models/model_catalog.local.json'
```

```dotenv
# Docker Compose: đường dẫn bên trong container
ONCOVISION_MODEL_CATALOG=/app/models/model_catalog.local.json
```

Local catalog phải cùng schema mà `validate_model_catalog_entry()` kiểm tra: `target`, `kind`, `modality`, `repo`, `file`, `sha256`, `license`, `license_evidence`, `labels`, và `evaluation` (dataset, modality trùng khớp, patient-split, metrics số, hash/URL báo cáo). `repo` là thông tin provenance, không kích hoạt tải. Evidence URL cần trỏ tới tài liệu mà người vận hành có quyền truy cập; không đưa thông tin định danh hoặc URL bí mật vào catalog dùng chung. File local được ignore bởi Git và build context; không đặt catalog riêng trong repo khác hoặc gửi lên dịch vụ ngoài.

Sau khi tự xác minh nguồn, quyền sử dụng, hash, kiến trúc, nhãn, modality, preprocessing và đánh giá độc lập, chủ dự án mới tự tạo entry local. Chạy `python entrypoints/run_doctor.py --skip-camera-check` để kiểm tra; lệnh này có thể deserialize model đủ điều kiện. Doctor pass chỉ là kiểm tra kỹ thuật, không chứng nhận độ chính xác hay clinical readiness.

## Cài dependency và chạy hệ thống

`requirements/requirements.txt`, `requirements/requirements-web.txt`, `requirements/requirements-dev.txt`, `requirements/requirements.lock` và `uv.lock` quản lý **package phần mềm**, không chứa checkpoint. Cài Python package có thể liên hệ package index; đó không phải tải model. Không có lệnh nào trong hướng dẫn này tải model.

Xem thêm: [kiến trúc](../docs/SYSTEM_ARCHITECTURE.md), [Docker](../docs/docker_deployment.md), [kiểm thử](../docs/testing.md).
