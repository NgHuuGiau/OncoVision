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
# 1. Sao chép mau bien moi truong
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

# 2. Tao secret lam mat cho session (chay o terminal PowerShell)
$bytes = New-Object byte[] 48
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
$secret = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
$content = Get-Content .env
$content = $content -replace '^ONCOVISION_SESSION_SECRET=.*$', "ONCOVISION_SESSION_SECRET=$secret"
Set-Content -Path .env -Value $content -Encoding ascii

# 3. Khoi dong web server boi Docker Compose
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d

# 4. Kiem tra suc khoe
Invoke-WebRequest -UseBasicParsing http://localhost:8000/healthz

# 5. Mo trinh duyet tai http://localhost:8000
```

Mặc định `ONCOVISION_SEED_DEMO_USERS=1` trong `.env.example` sẽ tạo 3 tài khoản mẫu khi chưa có user nào (chỉ dùng test ở máy):

| Tài khoản | Mật khẩu | Vai trò |
|-----------|----------|---------|
| admin | OncoVision | admin |
| clinician | OncoVision | clinician |
| viewer | OncoVision | viewer |

> Cảnh báo: 3 tài khoản trên chỉ dùng để test trên máy local. Không dùng trong production. Trong production hãy dùng `docker-compose.production.yml` (ép `ONCOVISION_SEED_DEMO_USERS=0`) và tạo tài khoản riêng bằng CLI.

## Đưa model vào hệ thống

Dự án không kèm model. Bạn tự chuẩn bị model hợp pháp, đặt theo quy ước:

```
models/pretrained/cancers/<key>/<modality>/
├── classifier.pt
├── detector.pt
└── volume.pt2 + volume.json
```

Ví dụ: `models/pretrained/cancers/brain/mri/classifier.pt`.

Sau đó đăng ký vào catalog `models/model_catalog.json` (hiện có 0 entry). Mỗi entry cần: license evidence URL, checkpoint SHA256, target/modality, nhãn, kích thước input, và báo cáo đánh giá tách theo bệnh nhân. Runtime chỉ nạp model đã admission (hash xác minh).

## Đưa dữ liệu vào phân tích

- Truy cập `http://localhost:8000`, đăng nhập, chọn nhóm bệnh/modality, tải ảnh lên qua giao diện web.
- Hỗ trợ DICOM, NIfTI, JPG, PNG (xem `docs/medical_imaging_guide.md`).
- Kết quả hiển thị trên web, có thểExport báo cáo.

## Dung hệ thống

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml down
```

Không dùng `down -v` neu muon luu du lieu (database, ket qua) trong volume Docker.

## Loi thuong gap

- `healthz` khong tra ve OK: kiem tra log container (`docker compose logs`), xem co thuat thi model/catalog chua.
- Web bao "chua co model suy inference": chua co model duoc admission trong catalog hoac modality khong khop. Kiem tra `models/model_catalog.json` va thu muc `models/pretrained/cancers/`.
- Khong dang nhap duoc: kiem tra da tao tai khoan chua (mac dinh 3 tk mau neu bat `ONCOVISION_SEED_DEMO_USERS=1`).

## Tai lieu khac

- `docs/docker_deployment.md`: trien khai Linux/VPS, domain HTTPS (Caddy)
- `docs/testing.md`: chay test, coverage
- `docs/SYSTEM_ARCHITECTURE.md`: kien truc he thong
- `docs/BUILD_GUIDE.md`: build file cai dat desktop EXE (neu can)

---

**Quyen ri ca pri va trang thai:** Checkpoint khong duoc commit, push, chia seth cong chung hoat dong dong hoi image Docker. Runtime chi doc artifact chu du an dat local va duoc catalog chap nhan. Khong co chuc nang tai mo tu dong. Nam file `yolo11n/s/m/l/x.pt` la model YOLO tong quat, khong phai model ung thư.