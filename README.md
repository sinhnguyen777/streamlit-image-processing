# Image Processing — Streamlit Project

Version: 1.0

Brief description
---
This is an example project demonstrating a variety of image processing techniques (point processing, spatial filtering, frequency-domain transforms, face detection/recognition, YOLO object detection/segmentation, and exercises from chapter 9 such as connected component counting and rice grain counting) through a Streamlit web interface.

Goals
---
- Provide an interactive interface to experiment with basic and advanced image processing methods.
- Demos include: face detection & recognition (OpenCV + ONNX + SFace model), YOLO (Ultralytics), and lecture exercises (Chapters 3, 4, 9,...).

Main files/tree
---
- `README.md` — this document.
- `Pipfile` — sample Pipenv environment (may be incomplete).
- `README_FACE_RECOGNITION.md` — placeholder for face recognition notes.
- `*.pt`, `*.onnx`, `svc.pkl`, `best.pt` — model files required by some pages (kept locally in your workspace).
- `pages/` — Streamlit pages (each file is a separate page):
  - `1_Load Image.py` — example image loader (shows `starry_night.jpg`).
  - `2_Face Recognition.py` — real-time face recognition demo using webcam; depends on `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx` and `svc.pkl`.
  - `3_Object Detection Yolo.py` — general Ultralytics YOLO interface (webcam/video/upload); requires `ultralytics` to run.
  - `4_Phát hiện trái cây Yolo.py` — fruit detection demo using `best.pt`.
  - `5_Chương 3.py` — point processing and basic filters (Negative, Log, Gamma, Histogram, etc.).
  - `6_Chương 4.py` — frequency-domain processing (DFT, highpass, notch, moire removal).
  - `7_Chương 9.py` — chapter 9 exercises: connected components and rice counting (UI similar to `5_Chương 3.py`).
  - `8_Collect_Face_Data.py`, `9_Train_Face_Recognition.py`, `10_Test_Face_Recognition.py`, `11_Tuỳ chọn.py` — pages under development or to be completed.
- `data/` — example images used in the project (e.g. `data/chuong3/`, `data/chuong4/`, ...).
- `starry_night.jpg`, `stop.jpg` — example images.

Dependencies
---
The project uses (at least) the following libraries:
- Python 3.11 (Pipfile contains `python_version = "3.11"`)
- streamlit
- opencv-python or opencv-contrib-python (FaceRecognizerSF / FaceDetectorYN require OpenCV >= 4.7 with contrib)
- numpy
- pillow
- ultralytics (for YOLO pages)
- joblib (for `svc.pkl` usage)

Note: `Pipfile` in the repo is a sample. Install required packages with pip or pipenv as shown below.

Installation (recommended: venv or pipenv)
---
Quick steps using pip + venv:

```bash
# create virtualenv
python3 -m venv .venv
source .venv/bin/activate

# upgrade pip
pip install --upgrade pip

# install core packages
pip install streamlit numpy pillow opencv-contrib-python joblib
# if you plan to run YOLO/Ultralytics pages:
pip install ultralytics
```

Using pipenv:

```bash
pip install pipenv
pipenv install --python 3.11
pipenv install streamlit numpy pillow opencv-contrib-python joblib ultralytics
pipenv shell
```

Models & resources
---
Make sure required model files are placed in the repository root (they are already present in your workspace):
- `face_detection_yunet_2023mar.onnx`
- `face_recognition_sface_2021dec.onnx`
- `svc.pkl` (SVM model for face recognition)
- `best.pt` (YOLO model used by the fruit detection page)
- optionally `yolo11*.pt` models used by `3_Object Detection Yolo.py`

If any of these are missing, the corresponding pages will raise errors. Model files are usually large and often kept locally rather than committed.

Labeling data (short checklist)
---
- Install LabelImg: `pip install labelImg`.
- Open your image folder, set Save Format → `YOLO`, and maintain a `classes.txt` file (one class name per line) so class IDs stay consistent.
- Draw bounding boxes and save: LabelImg will produce `.txt` files (YOLO format) with the same base name as each image.
- Arrange dataset before training: `images/train`, `images/val`, `labels/train`, `labels/val`.

After labeling and organizing data, you can use the YOLO/Ultralytics pages in this project to train or test models.

Running the Streamlit app
---
Activate your virtualenv and run:

```bash
streamlit run "Xử Lý Ảnh Số.py"
```

Or run a specific page, for example:

```bash
streamlit run pages/7_Chương\ 9.py
```

The UI will open in your browser (default http://localhost:8501).

Page summaries
---
1) Main page (`Xử Lý Ảnh Số.py`)
- Title page and sidebar navigation to the pages in the `pages/` folder.

2) `1_Load Image.py`
- Displays the example image `starry_night.jpg`.

3) `5_Chương 3.py` — Point processing & spatial filtering
- Sidebar to select techniques (Negative, Log, Power, Histogram, etc.).
- Upload image from sidebar, choose operation, then run to view results.

4) `6_Chương 4.py` — Frequency-domain processing
- Sidebar selects tasks (Spectrum, Highpass, Notch, Remove Moire).

5) `7_Chương 9.py` — Connected components & rice counting
- UI similar to `5_Chương 3.py`.
- 9.1 Connected Components: shows binary image and annotated component counts and sizes.
- 9.2 Count Rice: runs Top-hat → Otsu → filters small components and counts remaining components (uses `cv2.connectedComponents`).

Tips for improving rice counting
---
If counting is inaccurate:
1. Adjust the top-hat kernel size (currently `(81,81)`).
2. Try different preprocessing: CLAHE, GaussianBlur, adaptive thresholding.
3. Filter contours by `area` and aspect ratio.
4. Use watershed or clustering if grains are merged.

Operational notes & troubleshooting
---
- If `cv2.FaceDetectorYN` or `FaceRecognizerSF` imports fail, ensure `opencv-contrib-python` is installed and OpenCV >= 4.7.
- If YOLO pages report missing `ultralytics`, install `pip install ultralytics`.
- If Streamlit doesn't open, check the port (default 8501) and firewall settings.

Quick check after installation
---
1. Activate virtualenv

```bash
source .venv/bin/activate
```

2. Run the app

```bash
streamlit run "Xử Lý Ảnh Số.py"
```

3. Open http://localhost:8501 and choose the page you want.

Future improvements
---
- Complete pages 8–11 (collect, train, test face recognition).
- Add a `requirements.txt` for easy installation (`pip freeze > requirements.txt`).
- Improve rice counting with watershed, clustering, or a small detection CNN.
- Add unit tests for image-processing functions (consider moving logic into `src/processing.py`).

Contact
---
Project author: @sinhnguyen777

---
