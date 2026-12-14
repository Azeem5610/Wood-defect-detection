Project Summary: AI-Based Wood Defect Detection System
1. What am I building?
I am building an AI-powered wood defect detection and quality inspection system for a wood company.

The system will analyze images of wooden boards, detect visible defects, identify their categories and locations, and generate inspection results.

Potential defects include:
- Cracks and splits
- Dry knots
- Edge knots
- Small knots
- Sound knots
- Scratches, holes, and other visible abnormalities (potential future classes)
The overall objective is to automate or assist the company's manual wood quality inspection process.
2. What approach will I use?
Primary approach: Supervised Deep Learning using YOLO Object Detection.

I will use a pretrained YOLO model and fine-tune it on a wood-defect dataset using transfer learning.

The model will:
- Learn predefined defect categories from annotated images.
- Detect multiple defects in one image.
- Identify defect categories.
- Locate defects using bounding boxes.
I am choosing YOLO because it is suitable for object detection and provides both defect classification and approximate localization.

Possible future approach: Anomaly detection using PatchCore or other Anomalib models if the company has very few defective samples or needs to identify previously unseen abnormalities.

A hybrid approach combining YOLO and anomaly detection may also be explored later, but it is not part of the initial implementation.
3. Technology stack
Component	Technology
Programming	Python
Object detection	Ultralytics YOLO
Image processing	OpenCV
Visualization	Matplotlib
Model training	Google Colab GPU
Backend	FastAPI
Frontend	React + TypeScript
Database	PostgreSQL
Dataset annotation	Roboflow / CVAT

4. Current public dataset
I have selected the Wood Defect Detection Dataset from Roboflow.

Dataset: Wood Defect Detection on Roboflow
2,641
Training


755
Validation


377
Testing



Total: 3,773 images

Six existing classes:
1. dry_knot
2. edge_knot
3. small_knot
4. sound_knot
5. split
6. wave
The dataset already contains YOLO bounding-box annotations.
5. Current project implementation
Initial setup completed
My current project directory:
wood-defect-detection/
│
├── dataset/
│   ├── raw/
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── valid/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── test/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   └── data.yaml
│   │
│   └── processed/
│
├── notebooks/
├── runs/
├── src/
├── requirements.txt
├── README.md
└── .gitignore


Completed work
- Created the project directory and folder structure.
- Created and activated the Python virtual environment.
- Installed initial dependencies.
- Downloaded and extracted the public dataset.
- Created src/dataset_inspection.py.
- Successfully inspected the dataset.
- Verified image and label file counts.
Inspection results:
Split	Images	Label files
Train	2,641	2,641
Validation	755	755
Test	377	377

No missing image-label file pairs were found.
Current implementation status
The next task is to:
1. Correct the relative paths in data.yaml to match the actual directory structure.
2. Create src/visualize_dataset.py.
3. Visualize sample images with their YOLO bounding boxes.
4. Verify annotation quality and class IDs.
5. Analyze class distribution and dataset quality.
Model training has not started yet.
6. Planned end-to-end application workflow
Upload wooden board image


Image preprocessing (OpenCV)


YOLO Defect Detection Model

Detect classes and bounding boxes


Defect and Severity Assessment

Apply company-defined quality rules


Inspection Report

Annotated image, defect details, quality result


Save inspection history in PostgreSQL


7. Hardware and training strategy
My laptop:
- Intel Core i3-1115G4.
- 8 GB RAM.
- Integrated Intel UHD graphics.
- No NVIDIA GPU.
Therefore:
- Local machine: development, dataset inspection, and lightweight inference.
- Google Colab: model training using an available cloud GPU.
- Download trained YOLO weights and integrate them into the local FastAPI application.
8. Overall development roadmap
Phase	Status
Project setup	Completed
Dataset download	Completed
Dataset structural inspection	Completed
Annotation visualization and verification	Next
Dataset analysis and preparation	Pending
YOLO model training	Pending
Model evaluation	Pending
Local inference testing	Pending
FastAPI backend	Pending
React frontend	Pending
Production data testing	Pending

Important distinction: This public dataset is for our initial learning and proof of concept. The final system must eventually be tested and fine-tuned using actual images from the company's wood products and real quality standards.

In one sentence: I am building a computer vision-based wood quality inspection system using pretrained YOLO object detection, initially trained on a publicly annotated wood-defect dataset through Google Colab, with plans to integrate the trained model into a FastAPI and React web application.