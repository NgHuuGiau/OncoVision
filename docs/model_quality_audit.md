# Báo cáo kiểm định chất lượng model (ảnh chụp 2026-12-18)

Phương pháp: đối chiếu SHA256 với catalog local, nạp thật bằng loader dự án (không dùng demo probe),
dự đoán thử trên ảnh E:/data của từng nhóm. Mục chưa đo được để nguyên 'xử lý sau'.

> **Lưu ý về bảng dưới:** đây là ảnh chụp ngày 18/12 khi `E:/data` chưa được kết nối. Các dòng
> “KHÔNG CÓ DỮ LIỆU E:/data” chỉ đúng ở thời điểm đó. Kết quả exhaustive ngày 20/12 và lần chạy lại
> trên dữ liệu đã làm sạch nằm ở các mục cuối tài liệu.

| Slot | Ket luan | Bang chung |
|---|---|---|
| brain/mri/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| brain/mri/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| breast/mammogram/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| breast/ultrasound/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| breast/ultrasound/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| cervical/colposcopy/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| cervical/colposcopy/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| colorectal/endoscopy/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| kidney/ct/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| kidney/ct/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| liver/ct/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| lung/ct/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| lung/ct/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| lung/xray/classifier | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| pancreas/ct/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| pancreas/ct/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| prostate/mri/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| prostate/mri/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| stomach/endoscopy/classifier | DA THAY 2026-12-18 bang ResNet50 Gastrohub (binary abnormal/normal, test 4/4 anh mau cua space dung, conf 0.96-1.0); ban cu nghi gia giu o _quarantine/stomach-endoscopy-classifier-suspect.pt | labels=['abnormal', 'normal'] |
| stomach/endoscopy/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| thyroid/ultrasound/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| liver/ct/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| colorectal/endoscopy/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| kidney/mri/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| thyroid/ultrasound/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| cervical/pap/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| lung/xray/detector | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| breast/mammogram/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| brain/ct/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| kidney/ct/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=kidney labels=['tumor'] patch=(128, 128, 128) |
| liver/ct/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=liver labels=['tumor'] patch=(96, 160, 160) |
| lung/ct/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=lung labels=['tumor'] patch=(128, 128, 128) |
| pancreas/ct/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=pancreas labels=['tumor'] patch=(112, 160, 128) |
| breast/mri/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=breast labels=['lesion'] patch=(64, 128, 128) |
| colorectal/ct/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=colorectal labels=['colon cancer primaries'] patch=(64, 128, 128) |
| prostate/mri/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=prostate labels=['gland', 'lesion'] patch=(64, 224, 224) |
| stomach/ct/classifier | hash=OK | DA KIEM CHUNG (parity/accuracy vong truoc) | KHONG CO DU LIEU E:/data (o E: chua ket noi) - bo qua do hanh vi, xu ly sau |
| brain/mri/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=brain labels=['edema', 'nonenhancing', 'empty', 'enhancing'] patch=(128, 160, 112) |
| stomach/ct/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=stomach labels=['spleen', 'kidney_right', 'kidney_left', 'gallbladder', 'liver', 'stomach', 'pancreas', 'adrenal_gland_right', 'adrenal_gland_left', 'lung_upper_lobe_left', 'lung_lower_lobe_left', 'lung_upper_lobe_right', 'lung_middle_lobe_right', 'lung_lower_lobe_right', 'esophagus', 'trachea', 'thyroid_gland', 'small_bowel', 'duodenum', 'colon', 'urinary_bladder', 'prostate', 'kidney_cyst_left', 'kidney_cyst_right'] patch=(128, 128, 128) |
| thyroid/ct/volume | hash=OK | NAP THAT OK - chua do accuracy (thieu du lieu nhan) | manifest target=thyroid labels=['spleen', 'kidney_right', 'kidney_left', 'gallbladder', 'liver', 'stomach', 'pancreas', 'adrenal_gland_right', 'adrenal_gland_left', 'lung_upper_lobe_left', 'lung_lower_lobe_left', 'lung_upper_lobe_right', 'lung_middle_lobe_right', 'lung_lower_lobe_right', 'esophagus', 'trachea', 'thyroid_gland', 'small_bowel', 'duodenum', 'colon', 'urinary_bladder', 'prostate', 'kidney_cyst_left', 'kidney_cyst_right'] patch=(128, 128, 128) |

## Con thieu - xu ly sau

- Volume co tu cung: khong co checkpoint nnUNet co tu cung (chi co model noi mac tu cung - sai giai phau).
- Pap detector: khong co YOLO Pap cong khai (chi co classifier).
- Sieu am tien liet tuyen (classifier+detector): khong co weights cong khai.
- Kidney MRI detector: khong co YOLO than-MRI.
- Classifier noi soi da day thay the: khong co weights cong khai dung nhiem vu.
- ~20 slot modality phu (PET/CT, EUS, MRI gan...) va kiem dinh lam sang 0/11: can du lieu/huan luyen/nghien cuu moi.

## Vòng exhaustive 2026-12-20 (E:/data đã kết nối, test hết toàn bộ ảnh)

Phương pháp: SHA256 đối chiếu `models/model_catalog.local.json` (40 entries), nạp bằng loader của dự án,
dự đoán trên **toàn bộ 11.000 ảnh** trong `E:/data` (loại mask `*_mask`/`GT*` khỏi đầu vào).
Accuracy chỉ tính trên ảnh có nhãn trong tên file; detector báo cáo tỷ lệ ảnh có box (chưa có bbox ground-truth).

| Slot | Hash | Kết quả hành vi trên E:/data |
|---|---|---|
| brain/mri/classifier | OK | **acc 0.905** (905/1000); meningioma yếu nhất 0.753 |
| brain/mri/detector | OK | box ở 734/1000 ảnh |
| breast/ultrasound/classifier | OK | **acc 0.948** (459/484) |
| breast/ultrasound/detector | OK | box ở 415/484 ảnh |
| breast/mammogram/detector | OK | box ở 5/484 ảnh (data là siêu âm, detector mammogram nhãn 'item') |
| cervical/pap/classifier | OK | acc 0.316 (316/1000) — yếu |
| cervical/colposcopy/classifier | OK | chạy trên ảnh Pap (lệch modality): Cancer 749/1000 |
| cervical/colposcopy/detector | OK | box ở 365/1000 ảnh |
| colorectal/colonoscopy/classifier | NO_CATALOG_ENTRY | **NO_INPUT_IMAGES** — E:/data toàn mask GT, không có ảnh nội soi thật |
| colorectal/endoscopy/detector | OK | **NO_INPUT_IMAGES** (như trên) |
| kidney/ct/classifier | OK | Nhãn model nhị phân kidney_normal/kidney_tumor: Normal 398/398, Tumor 175/196, Cyst 242/290→tumor, Stone 89/116→normal |
| kidney/ct/detector | OK | box ở 462/1000 ảnh |
| liver/ct/classifier | OK | Nhãn No/Yes: Healthy 222/229 No; HCC 106/193 Yes; CC 68/192 Yes — nhạy ung thư kém (~45%) |
| liver/ct/detector | OK | box ở 464/1000 ảnh; xuất class-id số ngoài `names` |
| lung/ct/classifier | OK | **acc 0.758** (645/851); benign yếu 0.412 |
| lung/ct/detector | OK | box ở 203/1000 ảnh |
| lung/xray/classifier | OK | acc 0.0 — đây là model COVID (`covid` 942/1000), không phải ung thư |
| pancreas/ct/classifier | OK | **sụp nhãn**: `cancer` 1000/1000 |
| pancreas/ct/detector | OK | box ở 646/1000 ảnh; xuất class-id số ngoài `names` |
| prostate/mri/classifier | OK | **sụp nhãn**: `no` 520/520 |
| prostate/mri/detector | OK | box ở 84/520 ảnh; chủ yếu class-id số ngoài `names` |
| stomach/endoscopy/classifier | OK | **sụp nhãn**: `normal` 1000/1000 |
| stomach/endoscopy/detector | OK | box ở 134/1000 ảnh |
| thyroid/ultrasound/classifier | OK | gần sụp: `malignant` 992/1000 |
| thyroid/ultrasound/detector | OK | box ở 809/1000 ảnh |

Kết quả kèm theo: pytest full suite **556 passed**. `run_doctor --skip-camera-check` (host, `.env` trỏ catalog local):
11/11 nhóm vượt runtime probe, định vị + volume 3D có; kiểm định lâm sàng độc lập vẫn thiếu (0/11).
Lưu ý: container không truyền `ONCOVISION_MODEL_CATALOG` sẽ dùng catalog dùng chung trống và báo chưa sẵn sàng.

## Xử lý sau exhaustive (2026-12-20)

Chẩn đoán gốc rễ bằng các biến thể preprocessing (ImageNet/raw/BGR × FP16/FP32) trên các slot hỏng:

| Slot | Nguyên nhân gốc | Xử lý |
|---|---|---|
| pancreas/ct/classifier | Weights chết: mọi biến thể đều `cancer` conf 1.000 | Gỡ khỏi catalog local |
| prostate/mri/classifier | FP16 tràn số gây NaN; FP32 hết NaN nhưng vẫn lệch (`yes` 85%, conf 0.999), chưa có dữ liệu nhãn để xác minh | Sửa code FP32-fallback khi NaN + gỡ khỏi catalog |
| stomach/endoscopy/classifier | Sụp `normal` 1000/1000 qua pipeline RGB chuẩn (BGR cho kết quả khác nhưng không có nhãn để xác minh) | Gỡ khỏi catalog |
| thyroid/ultrasound/classifier | Sụp `malignant` 992/1000 qua pipeline RGB chuẩn | Gỡ khỏi catalog (detector giữ nguyên) |
| lung/xray/classifier | Model COVID (sai nhiệm vụ ung thư) | Gỡ khỏi catalog |
| cervical/pap/classifier | Accuracy 0.316 trên E:/data (nguồn tuyên bố 0.984 trên SIPaKMeD) — lệch dữ liệu/preprocessing gốc | Gỡ khỏi catalog |
| liver/ct/detector, pancreas/ct/detector, prostate/mri/detector | Head COCO 80 lớp nhưng `names` bị sửa thành 2 nhãn y khoa; cls id (45, 54, 74...) ngoài names | Gỡ khỏi catalog + code validate head `nc` vs `names` |
| kidney/mri/classifier | Entry trùng slot CT, file không có ở slot MRI | Gỡ khỏi catalog |
| colorectal/colonoscopy/classifier | Không có entry catalog, E:/data chỉ có mask GT | Giữ nguyên trạng thái bị bỏ qua (chưa có dữ liệu ảnh thật để xác minh) |

Mã nguồn đã sửa:

1. `medical/cnn_classifier.py` — wrapper tự chuyển FP32 và tính lại khi FP16 cho probs không hữu hạn (NaN/inf).
2. `medical/pipeline/analyzer.py` — `_classify_findings` nhận diện nhãn phủ định theo token
   (`kidney_normal`, `normal_thyroid`, `No` không còn bị gắn ác tính; `abnormal` không bị nhầm là phủ định);
   `_validate_detector_backend` chặn checkpoint lệch số lớp head/`names`; detector bỏ box có cls id ngoài `names`.
3. `models/model_catalog.local.json` — gỡ 10 entry hỏng/sai nhiệm vụ (40 → 30 entries);
   bản sao trước sửa tại temp `model_catalog.local.backup.2026-12-20.json` để khôi phục nếu cần.
4. `tests/unit/test_medical_pipeline.py` — thêm test nhãn phủ định ghép token, `abnormal` không phủ định,
   detector lệch head nc.

Xác minh lại: pytest **559 passed**; prostate loader cho probs hữu hạn 100%; 3 detector COCO bị validate chặn,
detector não pass; doctor ghi nhận 11 file local bị bỏ qua (đúng kỳ vọng) và 11/11 nhóm còn ít nhất một model
đã catalog vượt probe (classifier/detector/volume tùy nhóm). Chưa có kiểm định lâm sàng độc lập (0/11).

Chạy lại exhaustive toàn bộ 11.000 ảnh `E:/data` ngày 2026-12-22: 25/25 slot chạy xong, kết quả trùng khớp vòng 20/12;
khác biệt duy nhất là `prostate/mri/classifier` hết NaN (`mean_conf` 0.982, phân bố `yes` 429 / `no` 91) nhờ
FP32 fallback, và 10 slot đã gỡ catalog báo `NO_CATALOG_ENTRY` (không còn được nạp khi chạy hệ thống).

## Chạy lại trên E:/data đã làm sạch (2026-12-23)

Mask và ảnh trùng đã được tách sang `E:/data_quarantine` (không xóa), `E:/data` còn 9.272 file.
Chạy lại **18 classifier + 17 detector**, 0 lỗi runtime, 0 NaN. Accuracy là mức dataset, không tách bệnh nhân.

| Slot | Kết quả trên bộ đã dọn |
|---|---|
| brain/classifier (YOLO-cls) | acc 0.983 (995 ảnh); split Te 0.958 |
| brain/mri/classifier | acc 0.905; split Te 0.875 |
| breast/ultrasound/classifier | acc 0.950 (484 ảnh gốc) |
| kidney/ct/classifier | Normal vs Tumor 0.965; gộp 4 lớp thành nhị phân 0.842 |
| liver/ct/classifier | nhị phân No/Yes 0.532 |
| lung/ct/classifier | acc 0.754 trên 825 ảnh JPG có nhãn |
| breast/ultrasound/detector | top-label đúng 0.810 |
| brain/mri/detector | top-label đúng 0.936 (3 lớp, không có no_tumor) |
| kidney/ct/detector | top-label đúng 0.427 |
| pancreas, stomach, thyroid, prostate, cervical colposcopy | vẫn sụp nhãn hoặc lệch modality như bảng 20/12 |

`pytest` hiện tại: **560 passed** (2 warning, 20 subtests). Ruff và mypy sạch.
