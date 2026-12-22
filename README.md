# OncoVision

[![Python](https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.13-3776AB)](https://www.python.org/)
[![Windows](https://img.shields.io/badge/Windows-10%2F11-0078D6)](https://www.microsoft.com/windows)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11-111111)](https://www.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8)](https://opencv.org/)
[![PySide6](https://img.shields.io/badge/PySide6-Desktop%20UI-41CD52)](https://www.qt.io/qt-for-python)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Chat-009688)](https://fastapi.tiangolo.com/)
[![Medical](https://img.shields.io/badge/Medical-Screening-00A6A6)](docs/medical_imaging_guide.md)

OncoVision là hệ thống phần mềm nghiên cứu/demo để tiếp nhận, kiểm tra và xử lý ảnh y khoa bằng checkpoint do chủ dự án tự cung cấp. Ứng dụng không tự tìm, tải, huấn luyện hoặc gửi model ra ngoài; checkpoint và dữ liệu riêng phải ở máy/ổ đĩa do chủ dự án kiểm soát. Giao diện hỗ trợ DICOM, NIfTI, JPG, PNG cùng desktop (PySide6/QtWebEngine) và web (FastAPI).

> **Quyền riêng tư và trạng thái:** Checkpoint riêng không được commit, push, chia sẻ công khai hoặc đóng gói vào Docker image. Runtime chỉ đọc artifact được chủ dự án đặt local và được registry/catalog chấp nhận; không có chức năng tự tải model. Năm file `yolo11n/s/m/l/x.pt` là model YOLO tổng quát, không phải model ung thư. Danh sách 11 target trong giao diện/allow-list không có nghĩa model y khoa tương ứng đã tồn tại hoặc sẵn sàng chạy. Đây là phần mềm nghiên cứu/demo, không dùng để chẩn đoán hay quyết định điều trị; chưa có kiểm định lâm sàng độc lập.

## Chạy dự án

Web UI truy cập từ trình duyệt chỉ được phục vụ bằng **Docker Compose**; không khởi chạy entrypoint FastAPI trực tiếp bằng Python/Uvicorn trên host. Chat Desktop là chế độ riêng: khi người dùng chủ động mở nó, ứng dụng nhúng một server nội bộ trên `127.0.0.1` với port ngẫu nhiên; server đó không phải dịch vụ Docker và không chạy khi chỉ khởi động Compose.

### Yêu cầu
- Windows 10/11
- Docker Desktop ở chế độ Linux containers (Windows) hoặc Docker Engine + Compose plugin (Linux)
- Python 3.10–3.13 (khuyến nghị 3.12) chỉ cần cho kiểm thử, phát triển, desktop hoặc CLI; không cần Python host để chạy Web server Docker
- GPU NVIDIA có thể hiện diện, nhưng lock không khóa CUDA: `uv.lock` dùng `torch 2.8.0` / `torchvision 0.23.0` từ PyPI; CI và tài liệu chỉ xác nhận đường chạy CPU.
- Các file trong `requirements/` là **dependency phần mềm**, không phải model/checkpoint. Cài dependency có thể tải package từ package index; không tải trọng số model.

### Cài đặt công cụ Python (tùy chọn; không cần cho Web server Docker)
```powershell
# Mở terminal tại working copy được cấp quyền riêng tư.
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install uv==0.13.1
uv sync --locked --extra dev --no-install-project
```

Không chạy `pip install --upgrade torch torchvision` sau `uv sync`: thao tác đó vượt dependency lock. CUDA-specific wheel/index chưa được kiểm định trong cấu hình lock hiện tại; cần cập nhật `uv.lock` và export pip lock riêng trước khi phát hành môi trường GPU.

### Kiểm tra môi trường bằng Python (tùy chọn)
```powershell
python entrypoints/run_doctor.py --skip-camera-check
python entrypoints/run_smoke.py
```

### Chạy giao diện Chat AI (Desktop)
```powershell
python entrypoints/run_chat.py
```

Các lệnh desktop, camera và menu ở trên là chế độ riêng, không khởi chạy Web server Docker. Riêng Chat Desktop tự mở server nhúng trên loopback để hiển thị giao diện Qt.

### Chạy Camera Realtime
```powershell
python entrypoints/run_app.py
```

### Menu tổng hợp
```powershell
python entrypoints/run_menu.py
```

### Chạy Web server bằng Docker
Docker chạy **Web server FastAPI**; không chạy giao diện desktop. Đây là chế độ local, chỉ truy cập từ máy đang chạy Docker. Cần Docker Desktop ở chế độ Linux containers trên Windows.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
$content = Get-Content .env
if ($content -match '^ONCOVISION_SESSION_SECRET=$') {
    $secretBytes = New-Object byte[] 48
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($secretBytes) } finally { $rng.Dispose() }
    $secret = [Convert]::ToBase64String($secretBytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
    $content = $content -replace '^ONCOVISION_SESSION_SECRET=.*$', "ONCOVISION_SESSION_SECRET=$secret"
    Set-Content -Path .env -Value $content -Encoding ascii
}
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
docker compose --env-file .env -f deploy/docker-compose.yml ps
Invoke-WebRequest -UseBasicParsing http://localhost:8000/healthz
```

Sau khi container chạy, tạo tài khoản quản trị riêng. Thay vì ghi sẵn tài khoản/mật khẩu trong dự án, hãy nhập thông tin tại terminal; CLI sẽ hỏi mật khẩu:

```powershell
$adminUsername = Read-Host "Tên đăng nhập quản trị do bạn chọn"
$adminEmail = Read-Host "Email quản trị"
docker compose --env-file .env -f deploy/docker-compose.yml run --rm --no-deps onkovision python -m app.web_auth create-admin --username $adminUsername --email $adminEmail
```

Mở <http://localhost:8000> hoặc <http://127.0.0.1:8000> và đăng nhập bằng thông tin vừa tự tạo. `http://oncovision.local:8000` cũng dùng được nếu hostname đó đã được cấu hình trỏ về `127.0.0.1`. Không có tài khoản hay mật khẩu mặc định được đóng gói trong dự án. Dừng server mà vẫn giữ database/kết quả bằng:

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml down
```

Không dùng `down -v` nếu muốn giữ dữ liệu. Các volume Docker lưu database và kết quả; thư mục model local được mount read-only và không đóng gói vào image. Cách triển khai Linux/VPS với domain HTTPS (Caddy), vận hành và khắc phục sự cố xem [docs/docker_deployment.md](docs/docker_deployment.md).

### Build file cài đặt Desktop (EXE)
```powershell
python scripts/setup_build.py build_exe
```
Output path/dung lượng phụ thuộc môi trường build; chưa được benchmark lại cho lock hiện tại. Build không kèm checkpoint y khoa.

## Cấu trúc thư mục chính

```
OncoVision/
├── entrypoints/      # 9 điểm vào: run_chat.py, run_app.py, run_menu.py, run_doctor.py, run_medical.py, run_smoke.py, run_tests.py, web_app.py, launcher.py
├── app/              # Giao diện: camera_runtime/, chat_ui/ (PySide6 theme, storage, widgets)
├── core/             # Camera runner, model loader, hardware info
├── medical/          # Pipeline y khoa: validator, cnn_classifier, explainability (Grad-CAM), reporting, dataset (DICOM)
├── models/           # Catalog/hướng dẫn; checkpoint riêng chỉ nằm local, bị Git/Docker loại trừ
│   └── pretrained/cancers/<key>/<modality>/  # Vị trí checkpoint y khoa do chủ dự án tự cung cấp
├── output/           # Kết quả đầu ra (gitignored): onco.db (SQLite), captures/, chat/, medical/
├── deploy/           # Dockerfile, docker-compose.yml
├── docs/             # Tài liệu chi tiết
├── scripts/          # build và tiện ích bảo trì được theo dõi
├── static/           # CSS/JS cho web + model 3D (.glb)
├── templates/        # Jinja2 templates
├── config/           # YAML, Alembic, ruff
├── tests/            # Unit/integration tests; phạm vi và phần loại trừ xem docs/testing.md
└── utils/            # Helper: console, terminal UI, file, camera
```

## Model và luồng xử lý

OncoVision cung cấp **hệ thống tiếp nhận và chạy model**, không cung cấp/truyền tải checkpoint. Chủ dự án tự chuẩn bị model hợp pháp, kiểm soát quyền truy cập, đặt vào đúng target/modality và xác minh hợp đồng trước khi bật runtime. Các file local không được Git theo dõi và bị loại khỏi Docker image; Compose mount thư mục model local ở chế độ chỉ đọc.

Năm checkpoint YOLO11 sau đang có trong thư mục local `models/pretrained/`:

| File | Vai trò / giới hạn |
|---|---|
| `yolo11n.pt` | YOLO tổng quát, bản nhỏ nhất trong nhóm |
| `yolo11s.pt` | YOLO tổng quát |
| `yolo11m.pt` | YOLO tổng quát |
| `yolo11l.pt` | YOLO tổng quát |
| `yolo11x.pt` | YOLO tổng quát, bản lớn nhất trong nhóm |

Đây không phải checkpoint ung thư và không thể thay thế model y khoa theo target/modality. Tên file chỉ xác định slot; không xác nhận nguồn gốc, license, kiến trúc bên trong, nhãn, độ chính xác hay clinical readiness.

Model y khoa nếu được chủ dự án cung cấp sẽ đặt theo quy ước:

```
models/pretrained/cancers/<key>/<modality>/
├── classifier.pt        # model classifier, khi có hợp đồng và catalog hợp lệ
├── detector.pt          # detector Ultralytics; detector ONNX tùy backend
└── volume.pt2 + volume.json  # nhánh volume có giới hạn, chưa có admission hiện hành
```

Các tên thư mục là quy ước đường dẫn, không phải xác nhận model đã được cài. Catalog active hiện có `0` entry; vì vậy không có model ung thư nào được runtime chấp nhận. Để xem cấu trúc, định dạng, kiểm tra an toàn và trạng thái hiện hành, đọc [models/README.md](models/README.md).

### Kiểm tra model đã nhận đủ
```powershell
python entrypoints/run_doctor.py --skip-camera-check
```

### CLI suy luận ảnh y khoa
```powershell
# Phân tích 1 ảnh não (bắt buộc --target)
python entrypoints/run_medical.py analyze --image path/to/ảnh.jpg --patient-code BN001 --target brain --modality mri

# Validate & split dataset (không rò rỉ bệnh nhân)
python entrypoints/run_medical.py validate-dataset --csv dataset.csv
python entrypoints/run_medical.py split-dataset --csv dataset.csv --output dataset_split.csv

# Ước lượng cỡ mẫu kiểm định
python entrypoints/run_medical.py plan-validation --sensitivity 0.90 --specificity 0.85 --prevalence 0.20
```

Các lệnh inference chỉ hoạt động với checkpoint đã được xác minh/admission; catalog hiện rỗng nên medical inference chưa sẵn sàng. Không bật model bằng cách bỏ qua hash, sửa metadata cho doctor pass, hoặc dùng YOLO tổng quát như model ung thư.

## Trạng thái model (2026-12-17)

| Thành phần | Trạng thái |
|---|---|
| Checkpoint YOLO11 | Có 5 file local `n/s/m/l/x`; general-purpose, không phải model ung thư; không được Git/Docker phân phối |
| Checkpoint y khoa | Có thể có artifact local riêng; không xác minh chỉ từ tên file; không được Git/Docker phân phối |
| Catalog active | `models/model_catalog.json` có `0` entry; không có luồng tải model |
| Runtime readiness y khoa | Chưa sẵn sàng; model không trong catalog không được nạp/probe |
| Volume 3D | Có code/đường dẫn hạn chế; chưa có model được admission xác nhận |
| Kiểm định lâm sàng độc lập | ❌ Chưa có bằng chứng được phê duyệt cho model nào |
| Web UI (FastAPI) | Chỉ khởi chạy bằng Docker Compose; xem [hướng dẫn Docker](docs/docker_deployment.md) |
| Desktop (QtWebEngine) | Source entrypoint: `python entrypoints/run_chat.py` |
| Desktop EXE | Build script exists; build/release not verified in this assessment |
| Test suite | Xem lệnh chuẩn và phạm vi collection tại [docs/testing.md](docs/testing.md) |

> **Lưu ý:** Allow-list trong `config/medical_settings.yaml` chỉ kiểm soát target/modality được yêu cầu; nó không chứng minh có model hoặc model đã được đánh giá. Mọi kết quả chỉ dành cho nghiên cứu/demo, không thay thế bác sĩ và không được dùng cho chẩn đoán hay điều trị.

## Medical Pipeline

| Bước | Module | Mô tả |
|---|---|---|
| Validate | `medical/validator.py` | Kiểm tra ảnh đầu vào, modality, body region |
| DICOM parse | `medical/dataset.py` | Parse header, window/level rendering |
| CNN inference | `medical/cnn_classifier.py` | FP16 GPU, TTA, confidence calibration |
| Grad-CAM | `medical/explainability.py` | Heatmap vùng CNN tập trung |
| Pipeline video | `medical/pipeline/video_analysis.py` | Sampling, phân tích frame và tổng hợp detection |
| Pipeline volume 3D | `medical/pipeline/volume_analysis.py` | Nạp volume, inference, localization và báo cáo 3D |
| Chat UI | `app/chat_ui/` | Desktop (PySide6) + Web (FastAPI) chung giao diện |
| Báo cáo | `medical/reporting.py` | JSON/MD/HTML dashboard |

`MedicalImageAnalyzer` vẫn là orchestrator lớn (~2.2k dòng); video và volume 3D đã được tách thành module riêng mà không đổi giao diện công khai. Tách tiếp validation/reporting vẫn là công việc bảo trì tiếp theo.

## Tài liệu tham khảo

| File | Nội dung |
|---|---|
| [docs/archive/project_overview_2026-11-19.md](docs/archive/project_overview_2026-11-19.md) | Báo cáo lịch sử; không phải inventory hiện tại |
| [docs/README.md](docs/README.md) | Chỉ mục tài liệu, nguồn trạng thái chuẩn và hướng dẫn quyền riêng tư |
| [docs/BUILD_GUIDE.md](docs/BUILD_GUIDE.md) | Cài đặt và build desktop |
| [models/README.md](models/README.md) | Quy ước model và tình trạng checkpoint |
| [docs/clinical_validation_guide.md](docs/clinical_validation_guide.md) | Kiểm định lâm sàng |
| [docs/demo_guide.md](docs/demo_guide.md) | Chạy demo web và desktop |
| [docs/api.md](docs/api.md) | API, đăng nhập và xác thực |
| [docs/docker_deployment.md](docs/docker_deployment.md) | Chạy local bằng Docker và triển khai domain HTTPS |
| [docs/testing.md](docs/testing.md) | Kiểm thử, coverage và phạm vi collection |
| [scripts/README.md](scripts/README.md) | Danh sách scripts |
