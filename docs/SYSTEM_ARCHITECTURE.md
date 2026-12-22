# Kiến trúc hệ thống OncoVision

OncoVision là ứng dụng Python gồm Web server FastAPI và ứng dụng desktop PySide6, dùng SQLite để lưu ca bệnh và kết quả. Repository chứa mã ứng dụng, cấu hình, dependency và tài liệu; không phân phối model y khoa hay dữ liệu bệnh nhân.

> Đây là prototype nghiên cứu/demo, chưa được xác nhận là thiết bị chẩn đoán. Không dùng kết quả để chẩn đoán, điều trị hoặc quyết định chăm sóc bệnh nhân.

## Thành phần chính

| Thành phần | Trách nhiệm | Đường dẫn tiêu biểu |
|---|---|---|
| Entrypoints | Khởi chạy CLI, desktop, web server | `entrypoints/` |
| Web UI/API | FastAPI routes, xác thực, upload, trạng thái, trang HTML | `entrypoints/web_app.py`, `entrypoints/web/`, `templates/`, `static/` |
| Desktop UI | Giao diện PySide6/QtWebEngine, chat | `app/chat_ui/`, `app/camera_runtime/` |
| Xử lý y khoa | Xác thực đầu vào, pipeline phân tích, báo cáo | `medical/` |
| Runtime lõi | Phần cứng, nạp và chạy model | `core/` |
| Cấu hình & lưu trữ | Settings, migration, database, output | `config/`, `data/`, `output/`, `runs/` |
| Triển khai | Docker image, Compose, HTTPS tùy chọn | `deploy/` |
| Kiểm thử & tài liệu | Regression tests, hướng dẫn vận hành | `tests/`, `docs/` |

## Luồng xử lý

1. Người dùng đăng nhập, chọn file ảnh và khai báo nhóm ung thư/modality.
2. Server kiểm tra định dạng, dung lượng và tham số; lưu file vào `output/`.
3. Pipeline y khoa phân tích ảnh (khi runtime sẵn sàng) và sinh kết quả.
4. Kết quả hiển thị trên giao diện, có thể được bác sĩ rà soát, admin phê duyệt và xuất PDF.

Nếu thiếu model local, modality không khớp hoặc chưa sẵn sàng, luồng dừng và báo rõ trạng thái thay vì đoán kết quả.

## Triển khai

- Web server chỉ chạy qua Docker Compose (xem [docker_deployment.md](docker_deployment.md)); desktop/CLI là chế độ riêng.
- SQLite (`onco.db`) và kết quả nằm trong named volumes `oncovision_output`, `oncovision_data`.
- Cấu hình và tài nguyên mount read-only vào container; `.env` chứa secret và chỉ nằm local.
- Production có thể thêm Caddy để phục vụ HTTPS với domain riêng.

## Ranh giới an toàn

- Trạng thái **có file**, **nạp được**, **đánh giá độc lập** và **phê duyệt lâm sàng** là các mức khác nhau, không thay thế nhau.
- Không đưa checkpoint, catalog riêng, dữ liệu bệnh nhân, output hoặc secret vào Git, image hay dịch vụ bên ngoài.
- Kết quả chỉ hỗ trợ sàng lọc/nghiên cứu; chưa có kiểm định lâm sàng độc lập được chấp nhận.
