import os
import xml.etree.ElementTree as ET
from pathlib import Path
import shutil
from tqdm import tqdm

# Define class names
CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

# The script expects the dataset at ../dataset by default. Copy your original dataset inside
# or update the `dataset_dir` variable below if you want to keep it in a different path.

def convert_box(size, box):
    """Convert VOC bounding box to YOLO format"""
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def convert_annotation(xml_file, output_file):
    """Convert a single XML annotation to YOLO format"""
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)
    
    lines = []
    for obj in root.iter('object'):
        cls = obj.find('name').text
        if cls not in CLASSES:
            print(f"Warning: Unknown class '{cls}' in {xml_file}")
            continue
        
        cls_id = CLASSES.index(cls)
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), 
             float(xmlbox.find('xmax').text), 
             float(xmlbox.find('ymin').text), 
             float(xmlbox.find('ymax').text))
        
        bb = convert_box((w, h), b)
        lines.append(f"{cls_id} {' '.join([f'{x:.6f}' for x in bb])}\n")
    
    with open(output_file, 'w') as f:
        f.writelines(lines)


def main():
    # Define paths
    base_dir = Path(__file__).parent
    # This is expected to be a path outside the YOLO repo to avoid pushing the dataset
    dataset_dir = base_dir.parent / 'dataset'
    yolo_dir = base_dir / 'yolo_dataset'
    
    # Create YOLO dataset structure
    for split in ['train', 'valid']:
        (yolo_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    # Convert training set
    print("Converting training set...")
    train_xml_dir = dataset_dir / 'train_annotations'
    train_img_dir = dataset_dir / 'train_images'
    
    xml_files = list(train_xml_dir.glob('*.xml'))
    for xml_file in tqdm(xml_files, desc="Processing train"):
        img_name = xml_file.stem + '.jpg'
        img_file = train_img_dir / img_name
        
        if not img_file.exists():
            print(f"Warning: Image not found: {img_file}")
            continue
        
        # Convert annotation
        output_file = yolo_dir / 'labels' / 'train' / (xml_file.stem + '.txt')
        convert_annotation(xml_file, output_file)
        
        # Copy image
        shutil.copy(img_file, yolo_dir / 'images' / 'train' / img_name)
    
    # Convert validation set
    print("\nConverting validation set...")
    valid_xml_dir = dataset_dir / 'valid_annotations'
    valid_img_dir = dataset_dir / 'valid_images'
    
    xml_files = list(valid_xml_dir.glob('*.xml'))
    for xml_file in tqdm(xml_files, desc="Processing valid"):
        img_name = xml_file.stem + '.jpg'
        img_file = valid_img_dir / img_name
        
        if not img_file.exists():
            print(f"Warning: Image not found: {img_file}")
            continue
        
        # Convert annotation
        output_file = yolo_dir / 'labels' / 'valid' / (xml_file.stem + '.txt')
        convert_annotation(xml_file, output_file)
        
        # Copy image
        shutil.copy(img_file, yolo_dir / 'images' / 'valid' / img_name)

    print(f"\nConversion complete!")
    print(f"Training images: {len(list((yolo_dir / 'images' / 'train').glob('*.jpg')))}")
    print(f"Validation images: {len(list((yolo_dir / 'images' / 'valid').glob('*.jpg')))}")
    
    # Create data.yaml file - update path if you store dataset elsewhere
    data_yaml = f"""# Dataset configuration for YOLOv11
path: ../dataset
train: images/train
val: images/valid

# Classes
names:
  0: crazing
  1: inclusion
  2: patches
  3: pitted_surface
  4: rolled-in_scale
  5: scratches

# Number of classes
nc: 6
"""
    
    with open(yolo_dir / 'data.yaml', 'w') as f:
        f.write(data_yaml)
    
    print(f"\nCreated data.yaml at: {yolo_dir / 'data.yaml'}")

if __name__ == '__main__':
    main()
