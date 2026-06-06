# YOLO11 Helmet Detection Fine-Tuning

## Project Overview

This project demonstrates the complete workflow of fine-tuning a YOLO11 object detection model on a custom helmet detection dataset.

The project includes:

* Downloading a public helmet detection dataset
* Converting Pascal VOC XML annotations to YOLO format
* Creating train and validation datasets
* Training a YOLO11 model using PyTorch and CUDA
* Evaluating model performance using Precision, Recall, and mAP
* Running inference on custom images

---

## Dataset

Dataset: Helmet Detection Dataset

Classes:

* With Helmet
* Without Helmet

Original annotation format:

* Pascal VOC XML

Converted annotation format:

* YOLO TXT

---

## Project Structure

```text
YOLO_Training/
│
├── helmet_dataset/
│   └── data.yaml
│
├── convert_to_yolo.py
├── dataset_download.py
├── Train.py
├── README.md
└── .gitignore
```

---

## Annotation Conversion

The original dataset contains annotations in Pascal VOC XML format.

Example:

```xml
<object>
    <name>With Helmet</name>
    <bndbox>
        <xmin>29</xmin>
        <ymin>105</ymin>
        <xmax>82</xmax>
        <ymax>160</ymax>
    </bndbox>
</object>
```

The conversion script transforms these annotations into YOLO format:

```text
0 x_center y_center width height
```

where coordinates are normalized between 0 and 1.

---

## Model Training

Pretrained model:

```text
yolo11n.pt
```

Training configuration:

* Epochs: 20
* Image Size: 640
* Batch Size: 4
* Device: NVIDIA RTX 3050 GPU

Training was performed using Ultralytics YOLO and PyTorch with CUDA acceleration.

---

## Results

Validation Results:

| Metric    | Score |
| --------- | ----- |
| Precision | 0.801 |
| Recall    | 0.821 |
| mAP@50    | 0.859 |
| mAP@50-95 | 0.509 |

Class-wise Performance:

| Class          | mAP@50 |
| -------------- | ------ |
| With Helmet    | 0.938  |
| Without Helmet | 0.780  |

---

## Running the Project

### Install Dependencies

```bash
pip install ultralytics kagglehub torch torchvision torchaudio
```

### Download Dataset

```bash
python dataset_download.py
```

### Convert Annotations

```bash
python convert_to_yolo.py
```

### Train Model

```bash
python Train.py
```

---

## Skills Demonstrated

* Object Detection
* YOLO11 Fine-Tuning
* Transfer Learning
* PyTorch
* CUDA GPU Training
* Dataset Preparation
* Pascal VOC to YOLO Conversion
* Model Evaluation
* Computer Vision

---

## Future Improvements

* Train on larger helmet datasets
* Apply advanced data augmentation
* Export model to ONNX
* Integrate object tracking
* Build a real-time video analytics pipeline

```
```
