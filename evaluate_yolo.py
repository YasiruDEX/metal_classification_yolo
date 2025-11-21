from ultralytics import YOLO
import torch
from pathlib import Path

# Load the best trained model
model_path = 'runs/detect/yolo11n_metal_defect/weights/best.pt'
model = YOLO(model_path)

# Evaluate on validation set
print("Evaluating model on validation set...")
results = model.val(
    data='yolo_dataset/data.yaml',
    split='val',
    imgsz=640,
    batch=16,
    save_json=True,
    save_hybrid=True,
    plots=True
)

# Print metrics
print("\n" + "="*50)
print("Evaluation Results:")
print("="*50)
print(f"mAP@0.5: {results.box.map50:.4f}")
print(f"mAP@0.5:0.95: {results.box.map:.4f}")
print(f"Precision: {results.box.mp:.4f}")
print(f"Recall: {results.box.mr:.4f}")

# Per-class metrics
if hasattr(results.box, 'maps'):
    print("\nPer-class mAP@0.5:")
    class_names = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
    for i, (name, map_val) in enumerate(zip(class_names, results.box.maps)):
        print(f"  {name}: {map_val:.4f}")

print("\n" + "="*50)
print("Evaluation completed!")
print("="*50)
