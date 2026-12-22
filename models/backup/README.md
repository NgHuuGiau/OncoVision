# Backup và quarantine local

Tài liệu cũ tuyên bố các model backup đã bị xóa; thông tin đó không còn được dùng làm inventory. Thư mục này dành cho artifact local do chủ dự án tự quản lý, không phải runtime model directory.

- Không tải, xóa, đổi tên, di chuyển, ghi đè hoặc deserialize artifact chỉ dựa trên nội dung tài liệu cũ.
- Không commit/push checkpoint, model card/catalog riêng, hash inventory hoặc dữ liệu liên quan.
- Không đưa artifact vào Docker image; chỉ mount read-only khi có lý do vận hành rõ ràng.
- Artifact trong backup/quarantine không được runtime tự chọn và không chứng minh kiến trúc, license, chất lượng hay clinical readiness.

Trước khi thử nghiệm, xác minh nguồn, quyền sử dụng, hash, loader/preprocessing tương thích và dùng bản sao nếu test có thể ghi vào file. Xem [`models/README.md`](../README.md) để biết quy tắc hiện hành.
