import streamlit as st
import numpy as np
from PIL import Image
import cv2
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator

st.write('## Phát hiện trái cây trong ảnh')
model = YOLO('best.pt')

img_file_buffer = st.sidebar.file_uploader("Upload ảnh trái cây", type=["bmp", "png", "jpg", "jpeg"])

col1, col2 = st.columns(2)
org_frame = col1.empty()  # Container for original frame
ann_frame = col2.empty()  # Container for annotated frame

if img_file_buffer is not None:
    image = Image.open(img_file_buffer)
    # Chuyển sang cv2 để dùng sau này
    frame = np.array(image)
    frame = frame[:, :, [2, 1, 0]] # RGB -> BGR
    org_frame.image(image)
    if st.sidebar.button('Predict'):
        names = model.names
        frame = np.ascontiguousarray(frame)
        annotator = Annotator(frame)
        results  = model.predict(frame, conf = 0.6, verbose=False)

        boxes = results[0].boxes.xyxy.cpu()
        clss = results[0].boxes.cls.cpu().tolist()
        confs = results[0].boxes.conf.tolist()
        for box, cls, conf in zip(boxes, clss, confs):
            annotator.box_label(box,label = names[int(cls)] + ' %4.2f' % conf , txt_color=(255,0,0), color=(255,255,255))
        ann_frame.image(frame, channels="BGR")
