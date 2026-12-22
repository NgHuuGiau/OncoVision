# Thiết kế Triển khai & Môi trường

Tài liệu mô tả cách cài đặt, chạy và đóng gói OncoVision trong các hình thức khác nhau.

## 1. Yêu cầu hệ thống

| Thành phần | Yêu cầu |
|---|---|
| Hệ điều hành | Windows 10 / 11 |
| Python | 3.10 – 3.13 (khuyến nghị 3.12) |
| GPU | NVIDIA tuỳ chọn; lock hiện tại dùng PyTorch CPU-only (`2.15.0+cpu`) |
| Quản lý gói | `uv` (phiên bản 0.13.1) |
| Dung lượng | Phụ thuộc checkpoint do người dùng đưa vào |

## 2. Cài đặt môi trường phát triển

```powershell
# Mở PowerShell tại working copy source được cấp quyền riêng tư.
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install uv==0.13.1
uv sync --locked --extra dev --no-install-project
```

**Lưu ý quan trọng:**
- Không chạy `pip install --upgrade torch torchvision` sau `uv sync`; thao tác đó vượt dependency lock.
- CUDA-specific wheel/index chưa được kiểm định trong `uv.lock` hiện tại. Cần cập nhật `uv.lock` và export pip lock riêng trước khi phát hành môi trường GPU.

## 3. Kiểm tra môi trường

```powershell
python entrypoints/run_doctor.py --skip-camera-check
python entrypoints/run_smoke.py
```

- `run_doctor`: kiểm tra phần cứng, catalog model, trạng thái admit.
- `run_smoke`: kiểm tra khói (smoke test) các module quan trọng.

## 4. Chạy ứng dụng

Web server chỉ được triển khai bằng Docker Compose (mục 5); không khởi chạy FastAPI trực tiếp bằng Python/Uvicorn trên host. Các lệnh Python trong bảng dưới là ứng dụng desktop hoặc công cụ CLI riêng.

| Mục đích | Lệnh |
|---|---|
| Giao diện Chat AI (Desktop) | `python entrypoints/run_chat.py` |
| Giao diện Camera Realtime (Desktop) | `python entrypoints/run_app.py` |
| Menu tổng hợp | `python entrypoints/run_menu.py` |
| CLI phân tích ảnh y khoa | `python entrypoints/run_medical.py analyze ...` |
| Web server (FastAPI) | `docker compose --env-file .env -f deploy/docker-compose.yml up --build -d` |

## 5. Triển khai Web bằng Docker

Xem hướng dẫn chi tiết chạy server bằng Docker tại [docker_deployment.md](docker_deployment.md), bao gồm:

- Chuẩn bị `.env` và sinh `ONCOVISION_SESSION_SECRET`
- Chạy local trên Windows (PowerShell) và Linux (Bash)
- Tạo admin đầu tiên bằng CLI tương tác
- Các lệnh vận hành (`ps`, `logs`, `down`, `down -v`)
- Chạy production trên server Linux với domain + HTTPS qua Caddy
- Chạy với GPU / MONAI qua `Dockerfile.monai`
- Cấu trúc volume, giới hạn và khắc phục sự cố

Lệnh khởi động nhanh (local):

```powershell
Copy-Item .env.example .env
$secret = python -c "import secrets; print(secrets.token_urlsafe(48))"
$content = Get-Content .env
$content = $content -replace '^ONCOVISION_SESSION_SECRET=.*$', "ONCOVISION_SESSION_SECRET=$secret"
Set-Content -Path .env -Value $content -Encoding ascii
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
# Truy cập: http://127.0.0.1:8000
```

## 6. Build file cài đặt Desktop (EXE)

```powershell
python scripts/setup_build.py build_exe
```

- Output path/dung lượng phụ thuộc môi trường build; chưa được benchmark lại cho lock hiện tại.
- Build **không kèm checkpoint y khoa**; người dùng cuối tự đưa model vào sau.
- Xem chi tiết: `docs/BUILD_GUIDE.md`.

## 7. Biến môi trường quan trọng

| Biến | Mô tả | Bắt buộc |
|---|---|---|
| `ONCOVISION_SESSION_SECRET` | Khóa bí mật mã hóa session web | Có (cho web) |
| `PYTHONPATH` | Đường dẫn đến thư mục gốc dự án | Tuỳ chọn |
| `UV_PROJECT_ENVIRONMENT` | Đường dẫn venv khi dùng uv | Tuỳ chọn |

## 8. Giới hạn hiện tại

- Checkpoint y khoa **không được Git track**; working copy có file ignore chưa xác minh.
- Catalog `models/model_catalog.json` có 0 entry đủ điều kiện.
- Chưa có kiểm định lâm sàng độc lập.
- Build EXE chưa được benchmark/release verified cho lock hiện tại.
- Môi trường GPU (CUDA) chưa được khóa/xác minh.

## 9. Ràng buộc an toàn khi triển khai

- Chỉ dùng cho nghiên cứu/demo, **không dùng cho chẩn đoán hay quyết định điều trị**.
- Không exposes cổng 8000 ra internet công cộng mà không có reverse proxy + HTTPS.
- Luôn set `ONCOVISION_SESSION_SECRET` trước khi chạy web.
- Không commit file `.env` hoặc checkpoint vào Git.
