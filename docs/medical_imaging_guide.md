# Hướng dẫn hình ảnh y khoa

## Loại ảnh hỗ trợ

CT, MRI, PET/CT, X-quang, siêu âm, mammogram, nội soi và EUS.

## Định dạng file

| Định dạng | Mở rộng | Ghi chú |
|---|---|---|
| DICOM | `.dcm` | Chuẩn ảnh y khoa |
| NIfTI | `.nii`, `.nii.gz` | Ảnh não/3D |
| JPEG | `.jpg`, `.jpeg` | Ảnh dạng JPEG |
| PNG | `.png` | Ảnh dạng PNG |

Giới hạn upload qua web API: tối đa 200MB (xem [api.md](api.md)); giao diện tải phim hiển thị giới hạn 50MB cho ảnh.

## Các nhóm ung thư trong danh mục

| Nhóm | Mã | Modality phổ biến |
|---|---|---|
| Ung thư não | brain | MRI, CT |
| Ung thư phổi | lung | CT, X-quang |
| Ung thư vú | breast | Mammogram, Siêu âm |
| Ung thư dạ dày | stomach | Nội soi, CT |
| Ung thư đại trực tràng | colorectal | CT, MRI, Nội soi |
| Ung thư tuyến tiền liệt | prostate | MRI, CT |
| Ung thư cổ tử cung | cervical | Nội soi, Siêu âm |
| Ung thư thận | kidney | CT, MRI |
| Ung thư tụy | pancreas | CT, MRI |
| Ung thư tuyến giáp | thyroid | Siêu âm |
| Ung thư gan | liver | CT, MRI, PET/CT |

Đây là danh mục taxonomy được hỗ trợ về mặt phần mềm; không có nghĩa mọi nhóm đều có model sẵn sàng phân tích trên máy.

## Cách phân tích ảnh

1. Chuẩn bị ảnh (DICOM, NIfTI, JPG, PNG).
2. Chọn nhóm ung thư tương ứng.
3. Chọn modality (loại ảnh) đúng với file.
4. Chạy phân tích qua giao diện web hoặc desktop.
5. Xem kết quả: mức độ nguy cơ, nhãn dự đoán, vùng tổn thương/heatmap nếu có.

## Lưu ý y khoa

> **CẢNH BÁO**: Hệ thống chỉ hỗ trợ sàng lọc và nghiên cứu. Kết quả không dùng để chẩn đoán lâm sàng. Mọi trường hợp nghi ngờ ung thư cần được bác sĩ chuyên khoa đánh giá và kiểm định thêm.
