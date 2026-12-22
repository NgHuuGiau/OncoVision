# Chạy OncoVision bằng Docker

Tài liệu hướng dẫn chạy **Web server FastAPI** bằng Docker Compose. Container không chạy giao diện desktop (PySide6).

## Mô hình dịch vụ

| Dịch vụ | Mô tả | Cổng |
|---|---|---|
| `onkovision` | Web server FastAPI | `127.0.0.1:8000` (loopback) |
| `caddy` (chỉ production) | Reverse proxy + TLS tự động | `80`, `443` |

SQLite (`onco.db`) và kết quả phân tích lưu trong Docker named volumes `oncovision_output`, `oncovision_data` — dữ liệu không mất khi container dừng (trừ khi chạy `down -v`). Cấu hình, assets và thư mục `models/` được mount read-only.

## 1. Yêu cầu

- Docker Desktop (Windows, chế độ Linux containers) hoặc Docker Engine + Compose plugin (Linux).
- Cổng `8000` (hoặc `ONCOVISION_PORT`) chưa bị chiếm.
- Production: domain do bạn quản lý DNS, server có IPv4 công khai, firewall mở TCP `80`/`443`.

## 2. Chuẩn bị `.env`

```powershell
# Windows PowerShell - chỉ sinh secret khi giá trị còn trống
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
```

Biến quan trọng: `ONCOVISION_SESSION_SECRET` (bắt buộc production), `ONCOVISION_ENV` (`development`/`production`), `ONCOVISION_COOKIE_SECURE` (`1` khi dùng HTTPS), `ONCOVISION_PORT`, `ONCOVISION_DOMAIN` (production). **Không commit hoặc chia sẻ `.env`.**

## 3. Chạy local (HTTP)

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
docker compose --env-file .env -f deploy/docker-compose.yml ps
```

Truy cập: <http://localhost:8000>, <http://127.0.0.1:8000> hoặc <http://oncovision.local:8000> (nếu hostname đó trỏ về `127.0.0.1` trong file hosts).

Kiểm tra server: `Invoke-WebRequest -UseBasicParsing http://localhost:8000/healthz`.

### Tạo admin đầu tiên

Compose không tạo tài khoản/mật khẩu mặc định. CLI sẽ hỏi mật khẩu tương tác (tối thiểu 12 ký tự):

```powershell
$adminUsername = Read-Host "Tên đăng nhập quản trị"
$adminEmail = Read-Host "Email quản trị"
docker compose --env-file .env -f deploy/docker-compose.yml run --rm --no-deps onkovision python -m app.web_auth create-admin --username $adminUsername --email $adminEmail
```

Sau đó tạo thêm `clinician`/`viewer` tại trang `/admin/users`.

## 4. Lệnh vận hành

```powershell
# Trạng thái container
docker compose --env-file .env -f deploy/docker-compose.yml ps

# Log real-time
docker compose --env-file .env -f deploy/docker-compose.yml logs -f onkovision

# Dừng và xóa container (GIỮ volume dữ liệu)
docker compose --env-file .env -f deploy/docker-compose.yml down

# Xóa cả volume (MẤT DB VÀ KẾT QUẢ)
docker compose --env-file .env -f deploy/docker-compose.yml down -v

# Khởi động lại
docker compose --env-file .env -f deploy/docker-compose.yml restart onkovision
```

Sao lưu volume trước khi nâng cấp; không sao chép file SQLite đang mở bằng thao tác file thông thường.

## 5. Production với domain + HTTPS (Caddy)

1. Trỏ bản ghi `A` của domain về IPv4 server.
2. Trên server, tạo `.env` với `ONCOVISION_ENV=production`, `ONCOVISION_COOKIE_SECURE=1`, `ONCOVISION_DOMAIN=<domain>`, `ONCOVISION_SESSION_SECRET=<secret>`.
3. Tạo admin (thêm `-f deploy/docker-compose.production.yml` vào lệnh `run` ở trên).
4. Khởi chạy:

```bash
docker compose --env-file .env -f deploy/docker-compose.yml -f deploy/docker-compose.production.yml up --build -d
docker compose --env-file .env -f deploy/docker-compose.yml -f deploy/docker-compose.production.yml logs -f caddy
```

Caddy tự xin/gia hạn chứng chỉ TLS khi DNS và port `80`/`443` đã đúng. App chỉ publish cổng `8000` trên loopback; người dùng truy cập qua HTTPS.

## 6. Volume trong container

| Thư mục container | Nguồn | Mô tả |
|---|---|---|
| `/app/models` | `../models` (ro) | Model do người dùng đưa vào |
| `/app/assets` | `../assets` (ro) | Tài nguyên tĩnh |
| `/app/config` | `../config` (ro) | Cấu hình, Alembic |
| `/app/output` | `oncovision_output` | SQLite DB, báo cáo, ảnh, chat |
| `/app/data` | `oncovision_data` | Dữ liệu chạy |

## 7. Khắc phục sự cố

| Lỗi | Cách khắc phục |
|---|---|
| `port 8000 already allocated` | Đổi `ONCOVISION_PORT` trong `.env`, chạy lại `up --build` |
| Health check thất bại | Xem `logs -f onkovision`; kiểm tra `ONCOVISION_SESSION_SECRET` |
| Không tạo được admin | Kiểm tra `.env` và chạy lại lệnh `create-admin` |
| TLS không cấp được | Kiểm tra DNS A record, firewall `80/443`, xem log caddy |
| Container chạy nhưng browser không vào được | Kiểm tra container có publish port (`docker ps` phải thấy `127.0.0.1:8000->8000/tcp`) — dùng Compose thay vì `docker run` thiếu `-p` |

## 8. An toàn dữ liệu

- Chỉ chạy một web app replica (SQLite không hỗ trợ multi-writer).
- Bảo vệ `.env`, backup database và ảnh như dữ liệu nhạy cảm.
- Prototype nghiên cứu/demo, **chưa có kiểm định lâm sàng độc lập**; không dùng output để chẩn đoán hoặc quyết định điều trị.
