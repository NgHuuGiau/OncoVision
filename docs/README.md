# Tài liệu OncoVision

OncoVision là phần mềm nghiên cứu/demo hỗ trợ tiếp nhận, kiểm tra và phân tích hình ảnh y khoa (DICOM, NIfTI, PNG, JPG) qua giao diện web và desktop. Đây là prototype, không phải thiết bị chẩn đoán đã được phê duyệt.

## Tài liệu hiện hành

| Tài liệu | Nội dung |
|---|---|
| [README dự án](../README.md) | Giới thiệu, cài đặt và khởi chạy |
| [Kiến trúc hệ thống](SYSTEM_ARCHITECTURE.md) | Thành phần chính và luồng xử lý |
| [Cơ sở dữ liệu](DATABASE_SCHEMA.md) | Các bảng trong SQLite `output/onco.db` |
| [API](api.md) | Endpoint, xác thực và CSRF |
| [Docker](docker_deployment.md) | Chạy Web server local và triển khai production |
| [Demo](demo_guide.md) | Tài khoản demo và thao tác trên giao diện |
| [Kiểm thử](testing.md) | Chạy test suite và phạm vi xác minh |
| [Build](BUILD_GUIDE.md) | Đóng gói desktop EXE |
| [Hình ảnh y khoa](medical_imaging_guide.md) | Định dạng ảnh và nhóm ung thư hỗ trợ |
| [Kiểm định lâm sàng](clinical_validation_guide.md) | Nguyên tắc đánh giá độc lập |
| [Chất lượng model](model_quality_audit.md) | Kết quả đo model trên dữ liệu thử nghiệm (mức dataset) |
| [Lộ trình nghiên cứu](research_roadmap.md) | Hiện trạng và hướng xử lý cho từng nhóm ung thư |

## Tài liệu lịch sử

Thư mục [`archive/`](archive/) chứa các báo cáo audit, kế hoạch, tài liệu readiness và thiết kế hệ thống cũ. Chúng là ảnh chụp lịch sử, không phải inventory hay trạng thái hiện tại; đọc để tham khảo, không chạy các ví dụ bên trong như quy trình hiện hành.

## Ranh giới sử dụng

- Không commit checkpoint, catalog riêng, dữ liệu bệnh nhân, output hay secrets. `.env` chỉ nằm local.
- Có file, hash đúng, nạp được hoặc test pass không chứng minh độ chính xác, an toàn hay phê duyệt pháp lý.
- Không dùng kết quả để chẩn đoán hoặc quyết định điều trị. Mọi trường hợp nghi ngờ cần bác sĩ chuyên khoa đánh giá.
