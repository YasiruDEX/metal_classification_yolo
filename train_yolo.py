from ultralytics import YOLO
import torch

# Check for GPU
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Load YOLOv11 model
model = YOLO('yolo11n.pt')  # You can change to yolo11s, yolo11m, etc.

# Train the model
results = model.train(
    data='yolo_dataset/data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    name='yolo11n_metal_defect',
    device=0,  # Use GPU 0
    patience=10,
    save=True,
    plots=True,
    val=True,
    workers=4,
    pretrained=True,
    optimizer='auto',
    verbose=True,
    project='runs/detect'
)

print("\n" + "="*50)
print("Training completed!")
print("="*50)
