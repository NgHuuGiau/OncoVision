# Scripts được hỗ trợ

Tài liệu này chỉ mô tả tiện ích được theo dõi và sử dụng trong luồng dự án. Các script local bị Git-ignore, exploratory hoặc nằm trong thư mục archive không phải API được hỗ trợ; không chạy script tải/thu thập dữ liệu cũ.

## Entrypoints chính

| Nhu cầu | Lệnh |
|---|---|
| Kiểm tra hệ thống và readiness | `python entrypoints/run_doctor.py --skip-camera-check` |
| Kiểm tra preflight nhẹ | `python entrypoints/run_smoke.py` |
| Xem trạng thái medical runtime | `python entrypoints/run_medical.py status` |
| Chạy test | `python -m pytest -q` |
| Build desktop | `python scripts/setup_build.py build_exe` |

Doctor có thể probe/deserialise checkpoint đã qua admission; chỉ dùng với artifact đáng tin cậy. Smoke/doctor pass không chứng minh chất lượng hoặc hiệu lực y khoa.

## Model và network

- Chủ dự án tự cung cấp model; không có workflow tải checkpoint từ Hugging Face, GitHub hay server khác.
- `scripts/fetch_model.py` chỉ còn compatibility entrypoint để báo chức năng tải đã tắt. Lệnh `--all` và `--dry-run` đều kết thúc với lỗi rõ ràng, không gọi mạng.
- Năm YOLO11 (`n/s/m/l/x`) là file local tổng quát; không dùng như model ung thư và không đóng gói vào Git/Docker.
- Các file trong `requirements/` là dependencies phần mềm. Cài package có thể liên hệ package index, không tải checkpoint.
- Không tải, copy, đổi tên, ghi đè hay move model tự động. Catalog private được chọn bằng `ONCOVISION_MODEL_CATALOG` và phải lưu local.

## Kiểm tra hash local trên PowerShell

Để tính hash cho **một file do bạn chọn**, không nạp checkpoint:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'models\pretrained\yolo11n.pt'
```

Hash chỉ định danh byte; không xác minh nguồn, license, kiến trúc, nhãn hoặc độ chính xác. Không dán hash/path nhạy cảm vào issue công khai.

## Cấu trúc

- `entrypoints/`: lệnh CLI/server.
- `scripts/setup_build.py`: cấu hình build desktop.
- `scripts/fetch_model.py`: command legacy bị vô hiệu hóa, không phải downloader.
- Các script user-local bị ignore không được thống kê ở đây, không được đóng gói hoặc tự động chạy.

Không có lệnh commit/push trong quy trình scripts này.