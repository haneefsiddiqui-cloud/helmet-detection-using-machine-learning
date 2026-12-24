import os
import shutil
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from tkinter.scrolledtext import ScrolledText
import numpy as np
import cv2
from PIL import Image
from PIL import ImageTk
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter

class HelmetDetectionApp:

    # ============================ INIT ============================
    def __init__(self, root):
        self.root = root
        self.root.title("Helmet Detection using Machine Learning")
        self.root.geometry("1200x720")
        self.root.configure(bg="#ECEFF1")

        # ------------------ VARIABLES ------------------
        self.image_folder = ""
        self.annotation_folder = ""
        self.model = None
        self.class_names = ["No Helmet", "Helmet"]
        self.cropped_data_dir = os.path.abspath("cropped_dataset")

        self.last_confusion_matrix = None
        self.y_val = None
        self.y_pred = None

        # ------------------ GUI STRUCTURE ------------------
        self.create_title_frame()
        self.create_main_frames()
        self.create_left_panel()
        self.create_right_panel()

        self.log("Application started. Please upload datasets.", "INFO")

    # ============================ TITLE ============================
    def create_title_frame(self):
        title_frame = tk.Frame(self.root, bg="#263238", height=70)
        title_frame.pack(fill="x")

        tk.Label(
            title_frame,
            text="🪖 Helmet Detection System using Machine Learning",
            font=("Segoe UI", 20, "bold"),
            bg="#263238",
            fg="white",
        ).pack(pady=15)

    # ============================ MAIN FRAMES ============================
    def create_main_frames(self):
        self.main_frame = tk.Frame(self.root, bg="#ECEFF1")
        self.main_frame.pack(fill="both", expand=True)

        self.left_frame = tk.Frame(self.main_frame, bg="#37474F", width=320)
        self.left_frame.pack(side="left", fill="y")

        self.right_frame = tk.Frame(self.main_frame, bg="#FAFAFA")
        self.right_frame.pack(side="right", fill="both", expand=True)

    # ============================ LEFT PANEL ============================
    def create_left_panel(self):
        btn_style = {
            "font": ("Segoe UI", 11, "bold"),
            "fg": "white",
            "width": 26,
            "bd": 0,
            "pady": 8
        }

        tk.Label(
            self.left_frame,
            text="Controls",
            font=("Segoe UI", 14, "bold"),
            bg="#37474F",
            fg="white"
        ).pack(pady=15)

        tk.Button(self.left_frame, text=" Upload Image Folder",
                  bg="#4CAF50", command=self.upload_images, **btn_style).pack(pady=6)

        tk.Button(self.left_frame, text=" Upload Annotation Folder",
                  bg="#2196F3", command=self.upload_annotations, **btn_style).pack(pady=6)

        tk.Button(self.left_frame, text=" Preprocess & Train Model",
                  bg="#FF9800", command=self.train_model, **btn_style).pack(pady=6)

        tk.Button(self.left_frame, text=" Predict Image",
                  bg="#9C27B0", command=self.predict_image, **btn_style).pack(pady=6)

        tk.Label(self.left_frame, text="Visualizations",
                 font=("Segoe UI", 13, "bold"),
                 bg="#37474F", fg="white").pack(pady=20)

        tk.Button(self.left_frame, text=" Confusion Matrix",
                  bg="#E91E63", command=self.show_confusion_matrix, **btn_style).pack(pady=4)

        tk.Button(self.left_frame, text=" Class Distribution",
                  bg="#795548", command=self.show_class_distribution, **btn_style).pack(pady=4)

        tk.Button(self.left_frame, text=" Correct vs Misclassified",
                  bg="#3F51B5", command=self.show_correct_misclassified, **btn_style).pack(pady=4)

        tk.Button(self.left_frame, text=" Pixel Histogram",
                  bg="#FF5722", command=self.show_pixel_histogram, **btn_style).pack(pady=4)

    # ============================ RIGHT PANEL ============================
    def create_right_panel(self):
        tk.Label(
            self.right_frame,
            text="Output / Logs",
            font=("Segoe UI", 14, "bold"),
            bg="#FAFAFA"
        ).pack(anchor="w", padx=15, pady=10)

        self.text_area = ScrolledText(
            self.right_frame,
            font=("Consolas", 10),
            bg="#FFFFFF",
            fg="#000000",
            height=25
        )
        self.text_area.pack(fill="both", expand=True, padx=15, pady=5)

        # Result display frame
        self.result_frame = tk.Frame(self.right_frame, bg="#FAFAFA")
        self.result_frame.pack(fill="x", padx=15, pady=15)

        self.image_label = tk.Label(
            self.result_frame,
            bg="#FAFAFA",
            width=300,
            height=300
        )
        self.image_label.pack(side="left", padx=10)

        self.result_text = tk.Label(
            self.result_frame,
            text="Prediction will appear here",
            font=("Segoe UI", 16, "bold"),
            bg="#FAFAFA",
            fg="#263238",
            justify="left"
        )
        self.result_text.pack(side="left", padx=20)


    # ============================ LOGGER ============================
    def log(self, message, level="INFO"):
        prefix = {
            "INFO": " ",
            "SUCCESS": " ",
            "ERROR": " ",
            "WARN": " ",
            "STEP": " "
        }
        self.text_area.insert(tk.END, f"{prefix.get(level,'')} {message}\n")
        self.text_area.see(tk.END)

    # ============================ UPLOAD IMAGE FOLDER ============================
    def upload_images(self):
        self.image_folder = filedialog.askdirectory()
        if not self.image_folder:
            self.log("Image folder selection cancelled.", "WARN")
            return

        images = [f for f in os.listdir(self.image_folder)
                  if f.lower().endswith((".jpg", ".png", ".jpeg"))]

        self.log("Image dataset uploaded", "STEP")
        self.log(f"Path: {self.image_folder}")
        self.log(f"Total images found: {len(images)}", "SUCCESS")

    # ============================ UPLOAD ANNOTATIONS ============================
    def upload_annotations(self):
        self.annotation_folder = filedialog.askdirectory()
        if not self.annotation_folder:
            self.log("Annotation folder selection cancelled.", "WARN")
            return

        xmls = [f for f in os.listdir(self.annotation_folder) if f.endswith(".xml")]
        self.log("Annotation dataset uploaded", "STEP")
        self.log(f"Path: {self.annotation_folder}")
        self.log(f"Total XML files: {len(xmls)}", "SUCCESS")

    # ============================ PREPROCESS ============================
    def preprocess_data(self):
        self.log("Starting preprocessing...", "STEP")

        if os.path.exists(self.cropped_data_dir):
            shutil.rmtree(self.cropped_data_dir)

        os.makedirs(os.path.join(self.cropped_data_dir, "helmet"), exist_ok=True)
        os.makedirs(os.path.join(self.cropped_data_dir, "no_helmet"), exist_ok=True)

        helmet_count, no_helmet_count, skipped = 0, 0, 0

        for xml_file in os.listdir(self.annotation_folder):
            if not xml_file.endswith(".xml"):
                continue

            tree = ET.parse(os.path.join(self.annotation_folder, xml_file))
            root = tree.getroot()
            filename = root.find("filename").text
            image_path = os.path.join(self.image_folder, filename)

            if not os.path.exists(image_path):
                skipped += 1
                continue

            image = cv2.imread(image_path)

            for i, obj in enumerate(root.findall("object")):
                label = obj.find("name").text.lower().strip()
                if label in ["helmet", "with helmet"]:
                    folder = "helmet"
                    helmet_count += 1
                elif label in ["no helmet", "without helmet"]:
                    folder = "no_helmet"
                    no_helmet_count += 1
                else:
                    skipped += 1
                    continue

                box = obj.find("bndbox")
                xmin = int(box.find("xmin").text)
                ymin = int(box.find("ymin").text)
                xmax = int(box.find("xmax").text)
                ymax = int(box.find("ymax").text)

                crop = image[ymin:ymax, xmin:xmax]
                if crop.size == 0:
                    skipped += 1
                    continue

                crop = cv2.resize(crop, (64, 64))
                save_path = os.path.join(self.cropped_data_dir, folder, f"{filename}_{i}.jpg")
                cv2.imwrite(save_path, crop)

        self.log("Preprocessing completed", "SUCCESS")
        self.log(f"Helmet samples: {helmet_count}")
        self.log(f"No Helmet samples: {no_helmet_count}")
        self.log(f"Skipped samples: {skipped}", "WARN")

    # ============================ LOAD DATA ============================
    def load_cropped_data(self):
        X, y = [], []
        for label, folder in enumerate(["no_helmet", "helmet"]):
            path = os.path.join(self.cropped_data_dir, folder)
            if not os.path.exists(path):
                continue

            files = os.listdir(path)
            self.log(f"Loading {len(files)} images from '{folder}'")

            for img_name in files:
                img = cv2.imread(os.path.join(path, img_name))
                if img is None:
                    continue
                img = cv2.cvtColor(cv2.resize(img, (64, 64)), cv2.COLOR_BGR2GRAY)
                X.append(img.flatten())
                y.append(label)

        self.log(f"Total samples loaded: {len(y)}", "SUCCESS")
        self.log(f"Class distribution: {Counter(y)}")

        return np.array(X), np.array(y)

    # ============================ TRAIN ============================
    def train_model(self):
        if not self.image_folder or not self.annotation_folder:
            self.log("Upload image and annotation folders first!", "ERROR")
            return

        self.preprocess_data()
        X, y = self.load_cropped_data()

        if len(np.unique(y)) < 2:
            self.log("Only one class present. Training aborted.", "ERROR")
            return

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42)

        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.log("Training Random Forest model...", "STEP")
        self.model.fit(X_train, y_train)
        self.log("Model training completed", "SUCCESS")

        self.y_val = y_val
        self.y_pred = self.model.predict(X_val)
        self.last_confusion_matrix = confusion_matrix(y_val, self.y_pred, labels=[0, 1])

        report = classification_report(
            y_val, self.y_pred,
            labels=[0, 1],
            target_names=self.class_names,
            zero_division=0
        )

        self.log("Classification Report:", "STEP")
        self.log(report)

    # ============================ PREDICT ============================
    def predict_image(self):
        if not self.model:
            self.log("Model not trained yet!", "ERROR")
            return

        path = filedialog.askopenfilename()
        if not path:
            self.log("Prediction cancelled.", "WARN")
            return

        img = cv2.imread(path)
        img_disp = cv2.cvtColor(cv2.resize(img, (300, 300)), cv2.COLOR_BGR2RGB)

        img_gray = cv2.cvtColor(cv2.resize(img, (64, 64)), cv2.COLOR_BGR2GRAY)
        pred = self.model.predict(img_gray.flatten().reshape(1, -1))[0]
        prob = self.model.predict_proba(img_gray.flatten().reshape(1, -1))[0]

        label = self.class_names[pred]
        confidence = np.max(prob) * 100

        self.log(f"Prediction: {label} ({confidence:.2f}%)", "SUCCESS")

        # Display image
        imgtk = ImageTk.PhotoImage(Image.fromarray(img_disp))
        self.image_label.configure(image=imgtk)
        self.image_label.image = imgtk

        # Display prediction beside image
        self.result_text.config(
            text=f"🪖 Prediction Result\n\n"
                f"Class: {label}\n"
                f"Confidence: {confidence:.2f} %",
            fg="#2E7D32" if label == "Helmet" else "#C62828"
        )

    # ============================ VISUALIZATIONS ============================
    def show_confusion_matrix(self):
        if self.last_confusion_matrix is None:
            self.log("Train model first!", "ERROR")
            return
        sns.heatmap(self.last_confusion_matrix, annot=True, fmt="d",
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title("Confusion Matrix")
        plt.show()

    def show_class_distribution(self):
        X, y = self.load_cropped_data()
        counts = Counter(y)
        plt.bar(self.class_names, [counts.get(0, 0), counts.get(1, 0)])
        plt.title("Class Distribution")
        plt.show()

    def show_correct_misclassified(self):
        correct = [self.y_val[i] for i in range(len(self.y_val)) if self.y_val[i] == self.y_pred[i]]
        wrong = [self.y_val[i] for i in range(len(self.y_val)) if self.y_val[i] != self.y_pred[i]]

        plt.bar(self.class_names,
                [correct.count(0), correct.count(1)],
                label="Correct", alpha=0.7)
        plt.bar(self.class_names,
                [wrong.count(0), wrong.count(1)],
                label="Misclassified", alpha=0.7)
        plt.legend()
        plt.show()

    def show_pixel_histogram(self):
        X, _ = self.load_cropped_data()
        plt.hist(X.mean(axis=1), bins=20)
        plt.title("Pixel Intensity Histogram")
        plt.show()

# ============================ RUN ============================
if __name__ == "__main__":
    root = tk.Tk()
    app = HelmetDetectionApp(root)
    root.mainloop()
