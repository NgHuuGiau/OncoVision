# Thiết kế API Web (FastAPI)

Tài liệu mô tả thiết kế API của OncoVision trên nền tảng FastAPI. Web server chỉ chạy qua Docker Compose; không khởi chạy `entrypoints/web_app.py` hoặc Uvicorn trực tiếp trên host. Danh sách route thực tế và xác thực hiện hành xem tại [docs/api.md](api.md).

## 1. Cổng chạy

- Local Docker Compose: `http://localhost:8000` (hoặc `http://127.0.0.1:8000`)
- Khởi động: `docker compose --env-file .env -f deploy/docker-compose.yml up --build -d`
- Compose chỉ bind cổng local và dùng named volumes cho database/kết quả.

## 2. Xác thực & Phiên làm việc

- Sử dụng session-based auth, bảo mật bằng `ONCOVISION_SESSION_SECRET` (bắt buộc set trước khi chạy).
- Mã hóa token qua `itsdangerous` / `cryptography`.
- Vai trò: `admin` (quản lý catalog, model, người dùng) và `user` (chạy phân tích, xem báo cáo của mình).
- Endpoint chính:
  - `POST /auth/login` — đăng nhập, trả session token.
  - `POST /auth/logout` — hủy phiên.
  - `GET /auth/me` — thông tin người dùng hiện tại.

## 3. Endpoint phân tích y khoa

| Method | Endpoint | Mô tả | Quyền |
|---|---|---|---|
| `POST` | `/medical/analyze` | Upload ảnh + patient-code + target + modality, chạy suy luận | `user`, `admin` |
| `GET` | `/medical/status` | Trạng thái sẵn sàng của model, catalog | `user`, `admin` |
| `GET` | `/medical/report/{case_id}` | Xem/tải báo cáo của một ca | `user` (của mình), `admin` |
| `GET` | `/models/catalog` | Danh sách model đã admit | `user`, `admin` |

Payload mẫu cho `/medical/analyze` (multipart/form-data):
```json
{
  "image": "<file DICOM/NIfTI/JPG/PNG>",
  "patient_code": "BN001",
  "target": "brain",
  "modality": "mri"
}
```

## 4. Endpoint hệ thống

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/health` | Kiểm tra dịch vụ đang chạy |
| `GET` | `/docs` | Swagger UI tự động sinh từ FastAPI |
| `GET` | `/openapi.json` | Schema OpenAPI |

## 5. Giao diện web kèm theo

- Jinja2 templates trong `templates/`, tài nguyên tĩnh trong `static/`.
- Trang đăng nhập, trang phân tích ảnh, trang xem báo cáo, trang danh sách model.
- Có thể dùng cùng giao diện với desktop (chat_ui chung).

## 6. Ràng buộc bảo mật

- Bắt buộc `ONCOVISION_SESSION_SECRET` trước khi khởi động.
- Chỉ bind cổng local (`127.0.0.1`), không exposing công internet mà không có reverse proxy/HTTPS riêng.
- Đối với domain HTTPS, xem `docs/docker_deployment.md`.
- Mọi kết quả API chỉ dành cho nghiên cứu/demo, không dùng chẩn đoán bệnh nhân.

## 7. Ví dụ curl

```powershell
# Đăng nhập
curl -X POST http://127.0.0.1:8000/auth/login ^
  -H "Content-Type: application/x-www-form-urlencoded" ^
  -d "username=admin&password=..."

# Kiểm tra trạng thái model
curl http://127.0.0.1:8000/medical/status

# Phân tích ảnh
curl -X POST http://127.0.0.1:8000/medical/analyze ^
  -F "image=@path/to/ảnh.jpg" ^
  -F "patient_code=BN001" ^
  -F "target=brain" ^
  -F "modality=mri"
```
