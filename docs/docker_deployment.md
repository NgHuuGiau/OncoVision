# Chạy hệ thống Web bằng Docker Compose

## Yêu cầu
- Docker Desktop (Linux containers) hoặc Docker Engine + Compose plugin
- Không cần cài Python trên host

## Lệnh chạy (copy-paste)

```powershell
# 1. Sao chép mẫu biến môi trường
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

# 2. Tạo secret làm mật cho session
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

## Dừng hệ thống

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml down
```

Không dùng `down -v` nếu muốn giữ dữ liệu (database, kết quả) trong volume Docker.

## Tài khoản demo (chỉ local)

Khi `ONCOVISION_SEED_DEMO_USERS=1` trong `.env`, hệ thống tự tạo 3 tài khoản:

| Tài khoản | Mật khẩu | Vai trò |
|-----------|----------|---------|
| admin | OncoVision@2026 | admin |
| clinician | OncoVision@2026 | clinician |
| viewer | OncoVision@2026 | viewer |

> Cảnh báo: Chỉ dùng để test trên máy local. Không dùng trong production.
