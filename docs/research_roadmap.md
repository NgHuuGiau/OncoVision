# Lộ trình nghiên cứu OncoVision

Mục tiêu: dùng OncoVision cho **nghiên cứu**. Hệ thống không phải thiết bị chẩn đoán và chưa có kiểm định lâm sàng (0/11 nhóm).

Tài liệu này tổng hợp hiện trạng sau khi làm sạch `E:/data` ngày 22/12/2026 và các hướng giải quyết cho từng khoảng thiếu. Mọi model/dataset bên ngoài phải được kiểm tra license, hash, preprocessing và đánh giá tách theo bệnh nhân trước khi admit vào catalog.

## 1. Hiện trạng dữ liệu (sau làm sạch)

`E:/data` còn 9.272 file. Mask và ảnh trùng đã chuyển sang `E:/data_quarantine` (không xóa), manifest ở `E:/data_manifest.csv`.

| Nhóm | Thực tế | Nhãn |
|---|---|---|
| brain | MRI, 995 ảnh | có (4 lớp) |
| breast | ultrasound, 484 ảnh | có (3 lớp) |
| cervical | Pap smear, 1000 ảnh | chỉ nhóm tế bào (5 lớp SIPaKMeD) |
| colorectal | H&E histology, 511 ảnh | không có nhãn bệnh |
| kidney | CT, 998 ảnh | có (4 lớp) |
| liver | CT 256x256, 881 ảnh | có (5 lớp bệnh) |
| lung | CT, 974 ảnh | có cho 851 JPG, 149 PNG không nhãn |
| pancreas | CT, 909 ảnh | không có nhãn |
| prostate | histology H&E, 520 ảnh | không có nhãn |
| stomach | nội soi, 1000 ảnh | không có nhãn |
| thyroid | ultrasound xám, 1000 ảnh | không có nhãn |

Các nhóm thiếu nhãn không thể dùng để báo accuracy. Các nhóm lệch modality (cervical, colorectal, prostate, một phần lung) chỉ dùng được với model đúng modality.

## 2. Hiện trạng model

Tốt nhất trên dữ liệu hiện có (đã chạy lại toàn bộ 18 classifier + 17 detector trên bộ đã dọn, 0 lỗi):

- `brain/classifier.pt` (YOLO-cls, không trong catalog): accuracy 98,3% trên 995 ảnh brain.
- `brain/mri/classifier.pt`: accuracy 90,5%; split Te 87,5%; yếu nhất meningioma (recall 75,3%).
- `breast/ultrasound/classifier.pt`: accuracy 95,0% trên 484 ảnh gốc.
- `kidney/ct/classifier.pt`: Normal vs Tumor accuracy 96,5%; nếu gộp Cyst/Stone thành tumor còn 84,2%.

Trung bình:

- `lung/ct/classifier.pt`: accuracy 75,4%; benign recall chỉ 41,2%.
- `liver/ct/classifier.pt`: accuracy nhị phân 53,2%; recall Yes chỉ 41,4%.
- `cervical/pap/classifier.pt`: accuracy 31,8% (baseline đa số 21,4%).

Không dùng được (sụp nhãn hoặc sai modality):

- `pancreas/ct/classifier.pt`: 1000/1000 `cancer`.
- `prostate/mri/classifier.pt`: chạy trên histology, yes 430 / no 90.
- `stomach/endoscopy/classifier.pt`: 1000/1000 `normal`.
- `thyroid/ultrasound/classifier.pt`: 992/1000 `malignant`.
- `cervical/colposcopy/classifier.pt`: chạy trên Pap smear, `Normal` = 0.
- `colorectal/endoscopy/classifier.pt`: confidence trung bình 0,19.
- `lung/xray/classifier.pt`: model COVID, chạy trên CT.

Detector tạm được: `brain/detector.pt` (top-label đúng 93,6%), `breast/ultrasound/detector.pt` (top-label đúng 81,0%). Các detector COCO-head (`liver/ct`, `pancreas/ct`, `prostate/mri`) đã bị loại khỏi catalog và bị analyzer từ chối.

## 3. Hướng giải quyết theo nhóm

| Nhóm | Vấn đề chính | Hướng ưu tiên |
|---|---|---|
| brain | đã có model tốt | Giữ `brain/mri`; cân nhắc admit YOLO-cls sau khi có evaluation tách bệnh nhân |
| breast | tốt nhất hiện tại | Giữ; bổ sung mask pairing nếu cần segmentation |
| kidney | model nhị phân bỏ Cyst/Stone | Train/head 4 lớp hoặc dùng detector để phân biệt |
| lung | benign yếu, 149 PNG không nhãn | Bổ sung nhãn cho PNG; cân nhắc model 3D nodule trên LIDC-IDRI |
| liver | thiếu model 5 lớp | Dùng model CT đa lớp (HCC/Hemangioma/CC/AS/Healthy) nếu tìm được |
| cervical | Pap vs colposcopy lẫn nhau | Tách 2 bài toán: Pap smear classifier và colposcopy classifier riêng |
| colorectal | mask + H&E, không phải nội soi | Dùng classifier histology cho H&E; nếu muốn nội soi phải có ảnh nội soi thật |
| prostate | histology nhưng model MRI | Dùng model histology hoặc lấy dữ liệu MRI (PI-CAI) |
| stomach | không nhãn, model sụp | Lấy nhãn hoặc dùng model endoscopy đã train đúng bài toán |
| thyroid | không nhãn, model sụp | Lấy nhãn; detector hiện có thể dùng làm gợi ý |
| pancreas | không nhãn, model sụp | Lấy nhãn; model CT 3D/2D đúng bài toán |

## 4. Nguồn tham khảo tiềm năng (phải kiểm tra license/weights)

Đây là các repo nghiên cứu tìm được, **chưa** được xác minh license, checkpoint hay chất lượng:

- Cervical Pap: `xMane13/cervical-cancer-sipakmed` (đánh giá trung thực trên SIPaKMeD), `Chaitanya-go/HDFF-Cervix`.
- Cervical colposcopy: `natt25/colposcopy-lesion-classification` (tách bệnh nhân, kiểm soát leakage), `vlad-danaila/MobileNetV2_Ensemble_for_Cervical_Precancerous_Lesions_Classification`.
- Colorectal nội soi: `sing-group/deep-learning-colonoscopy`, `ndhieu2oo3/MixMamba-TransNet`.
- Prostate MRI: `DIAGNijmegen/picai_baseline`, `BIMCV-CSUSP/BIMCV-Prostate-Classification`.
- Liver CT: `hamzaelmassaoudy/multimodal-liver-tumor-classification`, `xinyuhwang/LiverTumorClassification`.
- Thyroid ultrasound: `wujciak/thyroid-ultrasound-vit`.
- Stomach endoscopy: `ali-119/StomaScope`, `O-Memis/gastric_cancer_endoscopy`.
- Pancreas CT: `Sylla9291/PanFlow-4T`, `mhoyor/pancreas-ctfm-xai`.
- Lung CT: `braylonhbrown72/lung-nodule-classifier` (LIDC-IDRI).

## 5. Thứ tự làm đề xuất

1. Lấy nhãn cho 4 nhóm chưa nhãn (hoặc loại khỏi báo cáo).
2. Chạy lại đánh giá trên dữ liệu đã dọn và cập nhật `docs/model_quality_audit.md`.
3. Với từng nhóm, chọn model đúng modality và đánh giá trên tập tách theo bệnh nhân.
4. Chỉ admit model vào catalog khi có license, hash, preprocessing và báo cáo evaluation khớp.
5. Kiểm định lâm sàng độc lập trước khi dùng cho bất kỳ mục đích ngoài nghiên cứu.

Lưu ý: mọi con số accuracy ở trên là mức dataset, có ảnh trùng và không tách theo bệnh nhân, nên không đại diện cho hiệu năng lâm sàng.
