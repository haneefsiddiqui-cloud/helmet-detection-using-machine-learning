# Helmet Detection System Using Machine Learning

A Python desktop application that classifies image inputs as **Helmet** or **No Helmet** using a Random Forest classifier.

## Project files

- `helmet_detection.py` — main Tkinter application.
- `requirements.txt` — Python dependencies.
- `dataset/` — original image and XML annotation archives.

## Dataset archives

The image archives are split into smaller ZIP files to make uploading to GitHub easier:

- `images_A_part1.zip`
- `images_A_part2.zip`
- `images_B_part1.zip`
- `images_B_part2.zip`
- `Annotations.zip`

The ZIP files are stored in `dataset/`. Extract them on your computer before running the application.

## Setup

Install Python 3.9 or later, then run:

```bash
pip install -r requirements.txt
```

## Prepare the dataset

1. Extract all four `images_*.zip` files into one folder named `images`.
2. Extract `Annotations.zip`. It contains an `Annotations` folder with XML files.
3. Run `helmet_detection.py`.
4. In the application, select the extracted `images` folder using **Upload Image Folder**.
5. Select the extracted `Annotations` folder using **Upload Annotation Folder**.
6. Click **Preprocess & Train Model**.

The application creates `cropped_dataset/` automatically during preprocessing. You do not need to upload that generated folder.

## Run

```bash
python helmet_detection.py
```

This is a Tkinter desktop application, so run it on a computer with a graphical desktop environment. It is not designed to display its GUI inside a standard Jupyter Notebook cell.

## Notes

- XML annotations must refer to image filenames that exist in the selected image folder.
- The current prediction function resizes the selected image as a whole to 64×64 before classification. It does not detect multiple people or locate helmet regions in a full-scene image.
- Dataset archives are included for project reproducibility. Check dataset licensing and attribution before redistribution.
