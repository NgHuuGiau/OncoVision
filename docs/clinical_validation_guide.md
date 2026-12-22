# Hướng dẫn kiểm định lâm sàng

## Tổng quan

Kiểm định lâm sàng là bước **bắt buộc** trước khi dùng OncoVision trong môi trường y tế thực tế. Framework hỗ trợ nằm trong `medical/clinical_validation.py`; tài liệu này tóm tắt quy trình.

> **Tình trạng:** Chưa có hồ sơ kiểm định độc lập được xác minh trong checkout hiện tại. Các công cụ lập cỡ mẫu/tạo báo cáo chỉ hỗ trợ quy trình, không chứng minh độ chính xác, an toàn, phê duyệt pháp lý hay clinical readiness. Không dùng kết quả để chẩn đoán hay quyết định điều trị.

## Quy trình 5 bước

### 1. Lập kế hoạch cỡ mẫu

Dùng `plan_binary_validation_sample_size(sensitivity=..., specificity=..., prevalence=..., margin=..., confidence=...)` để ước lượng số ca tối thiểu cần thiết cho cohort.

### 2. Chuẩn bị cohort độc lập

Cohort phải:

1. **Độc lập** với dữ liệu training.
2. **Tách theo bệnh nhân** - mỗi bệnh nhân xuất hiện một lần.
3. **Đa trung tâm** - ít nhất một cơ sở y tế khác (tốt nhất 2+).
4. Có **chuẩn tham chiếu** (gold standard) từ bác sĩ chuyên khoa.

Dữ liệu đầu vào dạng CSV với các cột bắt buộc: `patient_id`, `truth` (nhãn chuẩn), `prediction` (kết quả hệ thống).

### 3. Chạy hệ thống trên cohort

Phân tích từng ảnh trong cohort bằng pipeline hiện hành và ghi lại `patient_id`, `truth`, `prediction` cho từng ca.

### 4. Tạo báo cáo kiểm định

```python
from medical.clinical_validation import build_independent_validation_report

report_path = build_independent_validation_report(
    csv_path="validation_results.csv",
    output_path="output/validation/report.json",
    cohort_id="COHORT_ID",
)
```

Báo cáo chứa thông tin cohort, metrics (Accuracy, Precision, Recall, F1, Confusion Matrix), per-class metrics với Wilson 95% CI và trạng thái phê duyệt.

### 5. Phê duyệt

Chỉ hội đồng/đơn vị lâm sàng có thẩm quyền được phê duyệt sau khi xem xét cohort, giao thức, metric và rủi ro. Không tự điền tên bệnh viện, người duyệt, ngày hoặc nguồn dữ liệu mẫu vào báo cáo.

Đơn vị duyệt ký payload của báo cáo bằng khóa riêng Ed25519 giữ ngoài ứng dụng; `approval_signature` chứa chữ ký Base64. Ứng dụng chỉ đặt `clinical_validation_ready=True` khi chữ ký khớp PEM cấu hình qua `ONCOVISION_CLINICAL_APPROVAL_PUBLIC_KEY`. Không đưa khóa riêng vào repository hoặc máy chạy ứng dụng.

## Kiểm tra trạng thái

```python
from medical.clinical_validation import clinical_validation_status

is_valid, reason = clinical_validation_status(
    report_path="output/validation/report.json",
)

print("Hồ sơ đạt kiểm tra phần mềm; vẫn cần xác minh phê duyệt gốc độc lập." if is_valid else reason)
```

## Checklist trước khi triển khai

- [ ] Cohort độc lập, không trùng training data
- [ ] Mỗi bệnh nhân chỉ xuất hiện một lần
- [ ] Có chuẩn tham chiếu từ bác sĩ chuyên khoa
- [ ] Báo cáo đủ: người duyệt, ngày, nguồn dữ liệu, phương pháp ground truth, lý do cỡ mẫu, số cơ sở
- [ ] Metrics đạt ngưỡng tối thiểu theo yêu cầu lâm sàng
- [ ] Theo dõi drift và tái kiểm định định kỳ sau khi triển khai

## Lưu ý

1. **Không tự phê duyệt** - báo cáo phải được đơn vị lâm sàng độc lập phê duyệt.
2. Kết quả từ một bệnh viện không đủ để generalize.
3. Mỗi lần cập nhật model phải chạy lại kiểm định.

## Tham khảo

- `medical/clinical_validation.py` - framework
- `medical/metrics.py` - hàm tính metrics
