# Hướng dẫn demo nhanh

## 1. Chạy hệ thống
Xem [docker_deployment.md](docker_deployment.md) để khởi động Docker Compose.

## 2. Đăng nhập
Mở `http://localhost:8000/login`, đăng nhập với 1 trong 3 tài khoản demo:

| Tài khoản | Mật khẩu | Vai trò |
|-----------|----------|---------|
| admin | OncoVision@2026 | admin |
| clinician | OncoVision@2026 | clinician |
| viewer | OncoVision@2026 | viewer |

## 3. Thêm model vào hệ thống
Dự án không kèm model. Bạn tự chuẩn bị model hợp pháp, đặt theo quy ước:

```
models/pretrained/cancers/<key>/<modality>/
├── classifier.pt
├── detector.pt
└── volume.pt2 + volume.json
```

Sau đó đăng ký vào catalog local:

```powershell
python entrypoints/run_medical.py add-model `
  --file models/pretrained/cancers/brain/mri/classifier.pt `
  --target brain `
  --kind classifier `
  --modality mri `
  --license "MIT" `
  --license-evidence "https://example.com/model-card"
```

## 4. Phân tích ảnh
Đăng nhập, chọn nhóm bệnh/modality, tải ảnh lên qua giao diện web. Hỗ trợ DICOM, NIfTI, JPG, PNG.

> Phần mềm nghiên cứu/demo. Chưa có kiểm định lâm sàng độc lập. Không dùng để chẩn đoán.
