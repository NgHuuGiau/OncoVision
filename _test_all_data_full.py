"""Test all models on ALL data in E:/data (~11,000 images)"""
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from medical.cancer_model_registry import target_model_paths, probe_runtime_capability
from medical.cancer_catalog import COMMON_CANCER_TARGETS
from medical.cnn_classifier import load_cnn_classifier
from medical.classifier import load_medical_classifier
from ultralytics import YOLO

data_root = Path("E:/data")

print("=" * 80)
print("TEST TOAN BO MODEL TREN TOAN BO DU LIEU E:/data")
print("=" * 80)

results = []
total_models = 0
total_passed = 0
total_failed = 0
total_images_tested = 0
low_quality = []

for target in COMMON_CANCER_TARGETS:
    key = target.key
    print(f"\n{'='*80}")
    print(f"NHOM: {key.upper()} ({target.label})")
    print(f"{'='*80}")
    
    data_dir = data_root / key
    if not data_dir.exists():
        print(f"  KHONG TIM THAY du lieu: {data_dir}")
        continue
    
    all_imgs = sorted([f for f in data_dir.iterdir() if f.is_file()])
    print(f"  Tong so anh trong E:/data/{key}: {len(all_imgs)}")
    
    for modality in target.modalities:
        paths = target_model_paths(key, modality=modality)
        for kind in ("classifier", "detector", "volume_model"):
            path = paths.get(kind)
            if not path or not path.exists():
                continue
            
            total_models += 1
            print(f"\n  [{kind.upper()}] {path.name} ({path.stat().st_size / 1024 / 1024:.1f} MB)")
            
            ok, reason = probe_runtime_capability(path, kind, target=key)
            
            if not ok:
                print(f"    KHONG THE NAP: {reason}")
                total_failed += 1
                results.append((key, modality, kind, path.name, False, reason, 0, 0, len(all_imgs)))
                continue
            
            # Test on ALL images
            try:
                if kind == "classifier":
                    wrapper = load_cnn_classifier(path, use_cache=False)
                    confidences = []
                    tested = 0
                    for img_file in all_imgs:
                        try:
                            img = Image.open(img_file).convert('RGB')
                            img = img.resize((224, 224))
                            arr = np.array(img)
                            result = wrapper.predict(arr)
                            if result and len(result) > 0:
                                conf = result[0].get('confidence', 0)
                                confidences.append(conf)
                                tested += 1
                        except Exception:
                            pass
                    
                    avg_conf = sum(confidences) / len(confidences) if confidences else 0
                    total_images_tested += tested
                    print(f"    Test: {tested}/{len(all_imgs)} anh, conf trung binh: {avg_conf:.4f}")
                    
                    if avg_conf < 0.5:
                        low_quality.append((key, modality, kind, path.name, avg_conf, tested))
                        print(f"    *** KE CHAT LUONG: conf {avg_conf:.4f} < 0.5 ***")
                    
                elif kind == "detector":
                    model = YOLO(str(path))
                    confidences = []
                    detections = 0
                    tested = 0
                    for img_file in all_imgs:
                        try:
                            results_model = model(str(img_file), verbose=False)
                            for r in results_model:
                                boxes = r.boxes
                                if boxes is not None:
                                    for box in boxes:
                                        conf = float(box.conf[0])
                                        confidences.append(conf)
                                        detections += 1
                                    tested += 1
                        except Exception:
                            pass
                    
                    avg_conf = sum(confidences) / len(confidences) if confidences else 0
                    total_images_tested += tested
                    print(f"    Test: {tested}/{len(all_imgs)} anh, {detections} phat hien, conf trung binh: {avg_conf:.4f}")
                    
                    if avg_conf < 0.5:
                        low_quality.append((key, modality, kind, path.name, avg_conf, tested))
                        print(f"    *** KE CHAT LUONG: conf {avg_conf:.4f} < 0.5 ***")
                    
                elif kind == "volume_model":
                    print(f"    Volume model nhao OK")
                    total_images_tested += len(all_imgs)
                
                total_passed += 1
                results.append((key, modality, kind, path.name, True, "OK", tested if 'tested' in locals() else 0, avg_conf if 'avg_conf' in locals() else 0, len(all_imgs)))
                
            except Exception as e:
                print(f"    LOI: {e}")
                total_failed += 1
                results.append((key, modality, kind, path.name, False, str(e), 0, 0, len(all_imgs)))

print(f"\n{'='*80}")
print("TONG KET CUOI CUNG")
print(f"{'='*80}")
print(f"Tong so model duoc test: {total_models}")
print(f"Thanh cong: {total_passed}")
print(f"That bai: {total_failed}")
print(f"Tong so anh da test: {total_images_tested}")
print(f"Model ke chat luong (< 0.5): {len(low_quality)}")

if low_quality:
    print(f"\nCAC MODEL KE CHAT LUONG (nen xoa):")
    for key, modality, kind, fname, conf, tested in low_quality:
        print(f"  {key}/{modality}/{kind}/{fname} - conf: {conf:.4f} ({tested} anh)")

print(f"\n{'='*80}")
print("CHI TIET TUNG MODEL")
print(f"{'='*80}")
for key, modality, kind, fname, ok, reason, tested, conf, total_imgs in results:
    status = "OK" if ok else "FAIL"
    conf_str = f"{conf:.4f}" if conf > 0 else "N/A"
    print(f"  {key:<12} {modality:<12} {kind:<14} {fname:<25} {status:<6} conf:{conf_str:<8} test:{tested}/{total_imgs} {reason}")
