# Hướng dẫn chạy demo OncoVision

OncoVision là prototype nghiên cứu/demo cho phân tích hình ảnh y khoa. Danh mục có 11 nhóm ung thư nhưng runtime chỉ phân tích được khi máy có model local được chấp nhận; không coi danh sách target hay smoke test là bằng chứng model chạy được hay kết quả có giá trị lâm sàng.

## 1. Yêu cầu hệ thống

| Thành phần | Tối thiểu | Khuyến nghị |
|---|---|---|
| OS | Windows 10/11, Linux, macOS | Windows 11 |
| CPU | 4 cores | 8+ cores |
| RAM | 8 GB | 16+ GB |
| Docker | Docker Engine + Compose | Docker Desktop (Linux containers) — bắt buộc cho Web server |
| Python | Chỉ cho test/desktop/CLI (3.10–3.13) | 3.12 |
| Disk | 10 GB trống | 20+ GB |

## 2. Chạy demo Web bằng Docker

```bash
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
docker compose --env-file .env -f deploy/docker-compose.yml ps
```

Nếu chưa có `.env`, tạo theo [hướng dẫn Docker](docker_deployment.md#2-chuẩn-bị-env). Web server chạy tại <http://localhost:8000>.

### Truy cập và đăng nhập

1. Mở `http://localhost:8000`, `http://127.0.0.1:8000` hoặc `http://oncovision.local:8000` (cần dòng `127.0.0.1 oncovision.local` trong file hosts).
2. Không có tài khoản demo mặc định trong source hay trong volume mới. Tạo admin đầu tiên bằng CLI (mật khẩu do bạn nhập, tối thiểu 12 ký tự), theo [hướng dẫn Docker](docker_deployment.md#tạo-admin-đầu-tiên):

   ```powershell
   $adminUsername = Read-Host "Tên đăng nhập quản trị"
   $adminEmail = Read-Host "Email quản trị"
   docker compose --env-file .env -f deploy/docker-compose.yml run --rm --no-deps onkovision python -m app.web_auth create-admin --username $adminUsername --email $adminEmail
   ```

   Nếu bật `ONCOVISION_ALLOW_DEFAULT_ADMIN=1` (chỉ dùng cho local), hệ thống có thể tạo tài khoản admin mặc định với mật khẩu tạm `adminadminad` và bắt buộc đổi khi đăng nhập lần đầu. Không bật biến này ở production.

3. Sau khi đăng nhập, tạo thêm `clinician`/`viewer` tại trang `/admin/users`.

### Các trang chính

| Trang | URL | Mô tả |
|---|---|---|
| Trang chủ | `/` | Chat, upload ảnh, phân tích |
| Đăng nhập | `/login` | Đăng nhập hệ thống |
| Quản lý user | `/admin/users` | Tạo/sửa tài khoản (admin) |
| Danh sách ca | `/api/cases` | Ca bệnh được xem |
| Kiểm tra hệ thống | `/api/status` | Trạng thái hệ thống |
| Health check | `/healthz` | Server còn hoạt động |

### Phân quyền

| Role | Mô tả | Quyền |
|---|---|---|
| **admin** | Quản trị viên | Toàn quyền |
| **clinician** | Nhân viên y tế | Phân tích, rà soát ca |
| **viewer** | Người dùng | Chỉ xem kết quả đã duyệt |

## 3. Phân tích ảnh

### Qua giao diện Web

1. Truy cập trang chủ `/`.
2. Chọn **nhóm ung thư** (bắt buộc).
3. Chọn và xác nhận **modality** phù hợp với file; nếu không xác định được thì dừng, không đoán.
4. Kéo thả hoặc chọn file ảnh.
5. Bấm **Phân tích**.
6. Xem kết quả: mức độ nguy cơ, độ tin cậy, vùng phát hiện bất thường, khuyến nghị tiếp theo.

Khi không chọn nhóm ung thư, hệ thống thử tự xác định từ tên file và đặc điểm ảnh; kết quả tự động chỉ mang tính gợi ý, không phải chẩn đoán.

### Qua CLI

```bash
python entrypoints/run_medical.py analyze --image path/to/image.jpg --patient-code BN001 --target brain --modality mri
```

### Qua API

Cần đăng nhập đúng vai trò và CSRF token cho request ghi; xem [api.md](api.md).

## 4. Chạy demo Desktop

```bash
python entrypoints/run_chat.py
```

Ứng dụng PySide6 (Qt) với giao diện chat nhúng web UI: chat AI, upload ảnh, phân tích, lịch sử hội thoại. Chat Desktop tự mở server nội bộ trên loopback với port ngẫu nhiên; đây là chế độ riêng, không phải Web server Docker.

## 5. Kiểm tra hệ thống

```bash
# Smoke test
python entrypoints/run_smoke.py

# Health check toàn hệ thống
python entrypoints/run_doctor.py --skip-camera-check

# Health endpoint của web app trong Docker
docker compose --env-file .env -f deploy/docker-compose.yml exec -T onkovision curl -f http://localhost:8000/healthz
```

## 6. Khắc phục sự cố

| Lỗi | Cách xử lý |
|---|---|
| `port 8000 already allocated` | Đổi `ONCOVISION_PORT` trong `.env`, chạy lại `up --build` |
| Không đăng nhập được | Volume mới chưa có tài khoản; tạo admin theo hướng dẫn Docker |
| Trang không hiển thị | Kiểm tra container có publish port (`docker ps`), dùng Compose thay vì `docker run` thiếu `-p` |
| Health check thất bại | Xem log: `docker compose --env-file .env -f deploy/docker-compose.yml logs -f onkovision` |
