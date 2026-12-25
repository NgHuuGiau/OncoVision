# OncoVision

Hệ thống web phân tích ảnh y khoa (sàng lọc ung thư từ 11 nhóm), chạy bằng **Docker Compose**.
Dự án chỉ cung cấp **hệ thống**: không kèm model AI, không kèm dữ liệu bệnh nhân, không tự tải gì.
Người dùng tự đặt model và dữ liệu của họ vào máy riêng.

> Phần mềm nghiên cứu/demo. Chưa có kiểm định lâm sàng độc lập. Không dùng để chẩn đoán hay quyết định điều trị.

## Yêu cầu máy

- Windows 10/11 hoặc Linux
- Docker Desktop (Linux containers) hoặc Docker Engine + Compose plugin
- Không cần cài Python trên host để chạy Web server Docker

## Chạy bằng Docker (copy-paste)

```powershell
# 1. Sao chép mẫu biến môi trường
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

# 2. Tạo secret làm mật cho session (chạy trong PowerShell)
$bytes = New-Object byte[] 48
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
$secret = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
$content = Get-Content .env
$content = $content -replace '^ONCOVISION_SESSION_SECRET=.*$', "ONCOVISION_SESSION_SECRET=$secret"
Set-Content -Path .env -Value $content -Encoding ascii

# 3. Khởi động web server bằng Docker Compose
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d

# 4. Kiểm tra sức khỏe
Invoke-WebRequest -UseBasicParsing http://localhost:8000/healthz

# 5. Mở trình duyệt tại http://localhost:8000
```

Mặc định `ONCOVISION_SEED_DEMO_USERS=1` trong `.env.example` sẽ tạo 3 tài khoản mẫu khi chưa có user nào (chỉ dùng test ở máy):

| Tài khoản | Mật khẩu | Vai trò |
|-----------|----------|---------|
| admin | OncoVision@2026 | admin |
| clinician | OncoVision@2026 | clinician |
| viewer | OncoVision@2026 | viewer |

> Cảnh báo: 3 tài khoản trên chỉ dùng để test trên máy local. Không dùng trong production. Trong production hãy dùng `docker-compose.production.yml` (ép `ONCOVISION_SEED_DEMO_USERS=0`) và tạo tài khoản riêng bằng CLI.

## Thêm model vào hệ thống

Dự án không kèm model. Bạn tự chuẩn bị model hợp pháp, đặt theo quy ước:

```
models/pretrained/cancers/<key>/<modality>/
├── classifier.pt
├── detector.pt
└── volume.pt2 + volume.json
```

Ví dụ: `models/pretrained/cancers/brain/mri/classifier.pt`.

Sau đó dùng lệnh `add-model` để đăng ký vào catalog local (`models/model_catalog.local.json`):

```powershell
python entrypoints/run_medical.py add-model `
  --file models/pretrained/cancers/brain/mri/classifier.pt `
  --target brain `
  --kind classifier `
  --modality mri `
  --license "MIT" `
  --license-evidence "https://example.com/model-card" `
  --repo "local://user"
```

Lệnh sẽ:
1. Tính SHA256 của checkpoint.
2. Nạp thử runtime (classifier/detector/volume).
3. Đọc nhãn từ model.
4. Ghi entry vào catalog với trạng thái `unverified` (chưa kiểm chứng — cần đơn vị độc lập phê duyệt trước khi dùng lâm sàng).

Catalog active (`models/model_catalog.json` trong repo) hiện có 0 entry. Runtime chỉ nạp model đã admission (hash khớp catalog). Nếu muốn dùng catalog local riêng, hãy sao chép `models/model_catalog.local.json.example` sang `models/model_catalog.local.json` và set `ONCOVISION_MODEL_CATALOG` trong `.env`.

## Đưa dữ liệu vào phân tích

- Truy cập `http://localhost:8000`, đăng nhập, chọn nhóm bệnh/modality, tải ảnh lên qua giao diện web.
- Hỗ trợ DICOM, NIfTI, JPG, PNG (xem `docs/medical_imaging_guide.md`).
- Kết quả hiển thị trên web, có thể xuất báo cáo.

## Dừng hệ thống

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml down
```

Không dùng `down -v` nếu muốn giữ dữ liệu (database, kết quả) trong volume Docker.

## Lỗi thường gặp

- `healthz` không trả về OK: xem log container (`docker compose logs`), kiểm tra model/catalog đã được cấu hình chưa.
- Web báo "chưa có model suy inference": chưa có model được admission trong catalog hoặc modality không khớp. Kiểm tra `models/model_catalog.json` và thư mục `models/pretrained/cancers/`.
- Không đăng nhập được: kiểm tra đã tạo tài khoản chưa (mặc định 3 tài khoản mẫu nếu bật `ONCOVISION_SEED_DEMO_USERS=1`).

## Tài liệu khác

- `docs/docker_deployment.md`: triển khai Linux/VPS, domain HTTPS (Caddy)
- `docs/testing.md`: chạy test, coverage
- `docs/SYSTEM_ARCHITECTURE.md`: kiến trúc hệ thống
- `docs/BUILD_GUIDE.md`: build file cài đặt desktop EXE (nếu cần)

---

**Quyền riêng tư và trạng thái:** Checkpoint không được commit, push, chia sẻ công khai hoặc đóng gói vào Docker image. Runtime chỉ đọc artifact chủ dự án đặt local và được registry/catalog chấp nhận; không có chức năng tự tải model. Năm file `yolo11n/s/m/l/x.pt` là model YOLO tổng quát, không phải model ung thư.