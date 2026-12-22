# OncoVision API

Web API dùng FastAPI, chỉ chạy qua Docker Compose (xem [Docker](docker_deployment.md)).

- **Base URL**: `http://127.0.0.1:8000`
- **Auth**: session cookie `oncovision_session` (8 giờ) + CSRF token cho mọi request ghi.
- **Vai trò**: `admin` > `clinician` (staff) > `viewer` (chỉ đọc).
- **Lỗi JSON**: `{"ok": false, "detail": "..."}` kèm HTTP status tương ứng.

## Xác thực & tài khoản

| Method | Path | Ghi chú |
|---|---|---|
| GET | `/login` | Trang đăng nhập, form có `csrf_token` |
| POST | `/login` | Form `username`, `password`, `csrf_token` → 303 về `/`, hoặc 401 |
| POST | `/logout` | Xóa session → 303 về `/login` (cần CSRF) |
| GET/POST | `/forgot-password` | Yêu cầu và đặt lại mật khẩu bằng mã khôi phục |
| POST | `/forgot-password/request` | Gửi mã khôi phục qua email |
| GET/POST | `/change-credentials` | Bắt buộc khi tài khoản cần đổi thông tin đăng nhập |
| GET | `/admin/users` | Quản lý tài khoản (admin) |
| POST | `/admin/users/create` | Tạo tài khoản (admin) |
| POST | `/admin/users/{user_id}/update` | Sửa vai trò / trạng thái / mật khẩu (admin) |

Đăng nhập sai nhiều lần bị khóa tạm 15 phút (HTTP 429). Admin đầu tiên được tạo bằng CLI `python -m app.web_auth create-admin`.

## Ca bệnh & phân tích

| Method | Path | Quyền | Mô tả |
|---|---|---|---|
| GET | `/api/status` | đăng nhập | Trạng thái hệ thống y khoa |
| POST | `/api/upload` | admin, clinician | Upload ảnh/video y khoa (multipart `file`), tối đa 200MB |
| POST | `/api/analyze` | admin, clinician | Phân tích: `image_path`, `target_key`, `modality`, `patient_code`, `user_prompt`, ... |
| GET | `/api/cases` | đăng nhập | Danh sách ca được xem |
| GET | `/api/cases/{case_id}` | đăng nhập | Chi tiết ca |
| GET | `/api/cases/{case_id}/image` | đăng nhập | Ảnh của ca |
| GET | `/api/cases/{case_id}/pdf` | đăng nhập | Báo cáo PDF |
| POST | `/api/cases/{case_id}/assign` | admin | Gán ca cho bác sĩ |
| POST | `/api/cases/{case_id}/review` | clinician | Gửi kết quả duyệt |
| POST | `/api/cases/{case_id}/approve` | admin | Duyệt ca |
| POST | `/api/cases/{case_id}/link-patient` | admin | Liên kết ca với bệnh nhân |
| GET | `/api/public/cases/{public_code}` | viewer | Ca công khai (không dữ liệu định danh) |
| GET | `/api/public/cases/{public_code}/pdf` | viewer | PDF ca công khai |
| GET | `/api/clinicians`, `/api/viewers` | admin | Danh sách người dùng theo vai trò |

Target/modality phải nằm trong allow-list cấu hình; giá trị ngoài allow-list trả 400. Allow-list chỉ là danh mục hợp lệ, không có nghĩa runtime đã sẵn sàng phân tích.

## Hội thoại, cài đặt & tiện ích

| Method | Path | Quyền | Mô tả |
|---|---|---|---|
| GET | `/api/conversations` | admin | Danh sách hội thoại |
| GET | `/api/conversations/{conv_id}` | admin | Chi tiết hội thoại |
| POST | `/api/conversations/{conv_id}/messages` | admin | Thêm tin nhắn |
| DELETE | `/api/conversations/{conv_id}` | admin | Xóa hội thoại |
| GET/POST | `/api/settings` | đăng nhập | Đọc / lưu cấu hình |
| GET | `/api/anatomy/targets` | công khai | Danh sách target cho viewer 3D |
| GET | `/api/anatomy/organs?target=...&lang=vi` | công khai | Cơ quan cần highlight |
| GET | `/api/crop?image_path=...&bbox=...` | admin | Ảnh crop từ file trong `output/` |
| GET | `/output/{file_path}` | admin | Tải file trong `output/` |

## Health & hệ thống

| Method | Path | Ghi chú |
|---|---|---|
| GET | `/healthz`, `/health` | Không cần đăng nhập, `{"status": "ok"}` |
| GET | `/v1/models` | Không cần đăng nhập, danh sách model khả dụng |
| GET | `/openapi.json`, `/docs`, `/redoc` | Chỉ môi trường development |

## CSRF

Mọi POST/DELETE cần token khớp `session["csrf_token"]`:

- Header `X-CSRF-Token` (khuyến nghị cho API).
- Form field `csrf_token` chỉ chấp nhận ở `/logout`, `/admin/users/create`, `/admin/users/{user_id}/update`.

Token có trong `<meta name="csrf-token" content="...">` và form hidden field; token đổi sau mỗi lần đăng nhập nên phải lấy lại từ trang `/`.

```python
import re
import requests

session = requests.Session()
base = "http://127.0.0.1:8000"

login_page = session.get(f"{base}/login")
csrf = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', login_page.text).group(1)
session.post(f"{base}/login", data={"username": "<user>", "password": "<password>", "csrf_token": csrf})

main_page = session.get(f"{base}/")
csrf = re.search(r'name="csrf-token" content="([^"]+)"', main_page.text).group(1)

with open("scan.png", "rb") as f:
    upload = session.post(
        f"{base}/api/upload",
        files={"file": ("scan.png", f, "image/png")},
        headers={"X-CSRF-Token": csrf},
    ).json()

analyze = session.post(
    f"{base}/api/analyze",
    data={"image_path": upload["stored_path"], "target_key": "brain", "modality": "mri"},
    headers={"X-CSRF-Token": csrf},
).json()
```

## Mã lỗi

| Status | Ý nghĩa |
|---|---|
| 400 | Request sai: thiếu tham số, file/định dạng không hợp lệ, target/modality ngoài allow-list |
| 401 | Chưa đăng nhập / phiên hết hạn (API trả header `X-Login-Required: true`) |
| 403 | Sai CSRF, sai vai trò, hoặc viewer thực hiện thao tác ghi |
| 404 | Không tìm thấy |
| 411 | Thiếu `Content-Length` khi upload |
| 413 | Vượt dung lượng (upload > 200MB, form > 1MB) |
| 429 | Đang phân tích ca khác (1 ca đồng thời) hoặc đăng nhập bị khóa tạm |
| 500 | Lỗi server |

## Biến môi trường quan trọng

| Biến | Mặc định | Mô tả |
|---|---|---|
| `ONCOVISION_ENV` | development | `production` tắt `/docs`, bắt buộc session secret |
| `ONCOVISION_SESSION_SECRET` | sinh ngẫu nhiên | Bắt buộc ở production, tối thiểu 32 ký tự |
| `ONCOVISION_COOKIE_SECURE` | `0` | `1` khi phục vụ qua HTTPS |
| `ONCOVISION_PORT` | `8000` | Cổng host bind (loopback) |
| `ONCOVISION_HOST` | `127.0.0.1` | Bind address trong container |
| `ONCOVISION_MAX_CONCURRENT_ANALYSIS` | `1` | Số ca phân tích song song |
| `ONCOVISION_DB_PATH` | `output/onco.db` | Đường dẫn SQLite |
| `ONCOVISION_LOG_FORMAT` | `` | `json` để bật log JSON |

Chi tiết đầy đủ xem `.env.example`.

## Hành vi cần biết

- `/api/upload` chỉ nhận file khớp cả extension và magic bytes; ảnh không nhận diện được vẫn trả 200 với `detected_target: null` để UI báo "không thấy nhóm ung thư".
- `/api/analyze` không tự xác minh modality từ nội dung ảnh; người dùng chịu trách nhiệm chọn đúng.
- Kết quả chỉ hỗ trợ sàng lọc/nghiên cứu, không thay thế chẩn đoán của bác sĩ.
