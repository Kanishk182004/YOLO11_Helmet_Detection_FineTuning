import os
import shutil
import random
import xml.etree.ElementTree as ET

DATASET_PATH = r"C:\Users\dell\.cache\kagglehub\datasets\andrewmvd\helmet-detection\versions\1"

IMAGE_DIR = os.path.join(DATASET_PATH, "images")
ANNOTATION_DIR = os.path.join(DATASET_PATH, "annotations")

OUTPUT_DIR = "helmet_dataset"

CLASS_MAP = {
    "With Helmet": 0,
    "Without Helmet": 1
}

os.makedirs(f"{OUTPUT_DIR}/images/train", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/images/val", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/labels/train", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/labels/val", exist_ok=True)


def convert_box(size, box):
    w, h = size

    xmin, ymin, xmax, ymax = box

    x_center = ((xmin + xmax) / 2) / w
    y_center = ((ymin + ymax) / 2) / h

    width = (xmax - xmin) / w
    height = (ymax - ymin) / h

    return x_center, y_center, width, height


xml_files = os.listdir(ANNOTATION_DIR)

random.shuffle(xml_files)

split_idx = int(len(xml_files) * 0.8)

train_files = xml_files[:split_idx]
val_files = xml_files[split_idx:]


def process_files(files, split):

    for xml_file in files:

        tree = ET.parse(os.path.join(ANNOTATION_DIR, xml_file))
        root = tree.getroot()

        filename = root.find("filename").text

        width = int(root.find("size/width").text)
        height = int(root.find("size/height").text)

        yolo_lines = []

        for obj in root.findall("object"):

            class_name = obj.find("name").text
            class_id = CLASS_MAP[class_name]

            bbox = obj.find("bndbox")

            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)

            x, y, w, h = convert_box(
                (width, height),
                (xmin, ymin, xmax, ymax)
            )

            yolo_lines.append(
                f"{class_id} {x} {y} {w} {h}"
            )

        label_name = xml_file.replace(".xml", ".txt")

        with open(
            os.path.join(
                OUTPUT_DIR,
                "labels",
                split,
                label_name
            ),
            "w"
        ) as f:
            f.write("\n".join(yolo_lines))

        shutil.copy(
            os.path.join(IMAGE_DIR, filename),
            os.path.join(
                OUTPUT_DIR,
                "images",
                split,
                filename
            )
        )


process_files(train_files, "train")
process_files(val_files, "val")

print("Dataset conversion complete.")