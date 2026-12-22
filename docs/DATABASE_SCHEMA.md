# Cơ sở dữ liệu OncoVision

Ứng dụng dùng SQLite tại `output/onco.db` (được Docker volume `oncovision_output` giữ lại giữa các lần chạy). Schema ca bệnh quản lý bằng Alembic trong `config/alembic/`; các bảng xác thực và hội thoại được tạo tự động khi ứng dụng khởi động.

## Các bảng chính

| Bảng | Mục đích |
|---|---|
| `web_users` | Tài khoản, vai trò (`admin`, `clinician`, `viewer`), trạng thái hoạt động |
| `web_login_attempts` | Đếm số lần đăng nhập sai, khóa tạm theo user/IP |
| `web_recovery_requests` | Yêu cầu khôi phục mật khẩu qua email |
| `medical_cases` | Hồ sơ ca: mã ca/mã bệnh nhân, loại phim, vùng khảo sát, trạng thái, kết quả duyệt |
| `web_uploads` | Ảnh đã tải lên |
| `conversations`, `messages` | Lịch sử hội thoại chat |
| `settings` | Cấu hình người dùng |

## Nguyên tắc lưu trữ

- Không lưu ảnh y khoa thô trong CSDL; chỉ lưu đường dẫn và metadata, file nằm trong `output/`.
- Database, ảnh upload và kết quả phân tích không commit lên Git.
- Sao lưu volume trước khi nâng cấp; không dùng `docker compose ... down -v` nếu cần giữ dữ liệu.
- Chưa có kiểm định lâm sàng độc lập; dữ liệu chỉ dùng cho nghiên cứu/demo.
