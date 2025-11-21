# YOLO for Metal Surface Defect Detection

This repository contains scripts to train and evaluate YOLOv11 models on the NEU-DET dataset (metal surface defects).

Files:
- `convert_voc_to_yolo.py` - convert Pascal VOC annotations to YOLOv11 format and prepare `yolo_dataset`
- `train_yolo.py` - start YOLO training using `ultralytics` package
- `evaluate_yolo.py` - evaluate best model on validation set
- `requirements.txt` - minimal requirements

General steps:
1. (Optional) Run `python3 convert_voc_to_yolo.py` to create `yolo_dataset/` using the dataset at `../dataset/`.
2. Install requirements: `pip install -r requirements.txt`.
3. Start training: `python3 train_yolo.py` (set `device` in script if needed).
4. Evaluate: `python3 evaluate_yolo.py`.

If you want to include the dataset inside this repository, remove `/dataset/` from `.gitignore` and add it — otherwise, use a separate storage or Git LFS for dataset files.
