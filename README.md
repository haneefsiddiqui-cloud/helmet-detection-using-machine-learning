# Helmet Detection System Using Machine Learning

A Python desktop application that classifies images as **Helmet** or **No Helmet** using a Random Forest classifier.

## Features

- Select an image dataset folder.
- Select the corresponding Pascal VOC XML annotation folder.
- Crop annotated objects and prepare 64×64 image samples.
- Train a Random Forest classifier.
- Predict whether a selected image belongs to the Helmet or No Helmet class.
- View a classification report, confusion matrix, class distribution, correct-vs-misclassified chart, and pixel-intensity histogram.

## Project structure

```text
helmet-detection-using-machine-learning/
├── helmet_detection.py
├── requirements.txt
├── README.md
├── .gitignore
└── screenshots/
```

## Requirements

- Python 3.9 or later
- Tkinter (usually included with standard Python installations; on some Linux systems it must be installed separately)
- The Python packages listed in `requirements.txt`

## Installation

1. Download or clone this repository.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset layout

Keep your dataset outside the GitHub repository if it is large. The application asks you to select the image and annotation folders when it runs.

The image folder should contain the images referenced by the XML files. The annotation folder should contain Pascal VOC-style `.xml` files with a `<filename>`, `<object>`, `<name>`, and `<bndbox>` element.

Example:

```text
your-dataset/
├── images/
│   ├── image1.jpg
│   └── image2.jpg
└── annotations/
    ├── image1.xml
    └── image2.xml
```

The class names recognized by the current code are:
- `helmet` or `with helmet`
- `no helmet` or `without helmet`

## Run the application

Run this from a local terminal (not a notebook cell):

```bash
python helmet_detection.py
```

The Tkinter desktop window will open. Use the buttons in this order:

1. Upload Image Folder
2. Upload Annotation Folder
3. Preprocess & Train Model
4. Predict Image or open one of the visualization buttons

**Note:** This project uses Tkinter for its graphical interface. It is intended to run as a local desktop application. Tkinter windows may not work reliably inside Jupyter Notebook environments.

## Dataset and generated files

The dataset and generated `cropped_dataset/` are not included in this repository. The cropped samples are generated locally when preprocessing runs. Do not commit large datasets or generated training data to GitHub.

## Limitations

This is an academic/demo machine-learning project. Prediction quality depends on the quality, balance, and variety of the annotated training dataset. The current implementation resizes full prediction images to 64×64 for classification; it does not detect and crop a helmet region from an arbitrary full-scene image.

## Author

Add your name and project details here.
