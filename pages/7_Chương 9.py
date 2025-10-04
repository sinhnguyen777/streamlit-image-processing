import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Define the constant L
L = 256

def ConnectedComponents(imgin):
    nguong = 200
    _, temp = cv2.threshold(imgin, nguong, L-1, cv2.THRESH_BINARY)
    imgout = cv2.medianBlur(temp, 7)
    dem, label = cv2.connectedComponents(imgout, None)

    a = np.zeros(dem, np.int32)
    M, N = label.shape
    for x in range(0, M):
        for y in range(0, N):
            r = label[x,y]
            if r > 0:
                a[r] = a[r] + 1
    s = 'Co %d thanh phan lien thong' % (dem-1)
    cv2.putText(imgout, s, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255))
    for r in range(1, dem):
        s = '%3d %5d' % (r, a[r])
        cv2.putText(imgout, s, (10, (r+1)*20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255))
    return imgout

def RemoveSmallRice(imgin):
    # Làm đậm bóng đổ của hạt gạo dùng biến đổi top-hat
    w = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
    temp = cv2.morphologyEx(imgin, cv2.MORPH_TOPHAT, w)

    # Áp dụng ngưỡng Otsu để phân ngưỡng tự động
    _, temp = cv2.threshold(temp, 0, L-1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Lọc nhiễu bằng cách loại bỏ các thành phần nhỏ hơn một ngưỡng nhất định
    dem, label = cv2.connectedComponents(temp, None)
    a = np.zeros(dem, np.int32)
    M, N = label.shape
    for x in range(0, M):
        for y in range(0, N):
            r = label[x, y]
            if r > 0:
                a[r] += 1

    # Xác định ngưỡng kích thước tối thiểu dựa trên kích thước trung bình của các hạt gạo
    avg_size = np.mean([size for size in a if size > 0])
    min_size = 0.5 * avg_size

    imgout = np.zeros((M, N), np.uint8)
    for x in range(0, M):
        for y in range(0, N):
            r = label[x, y]
            if r > 0 and a[r] >= min_size:
                imgout[x, y] = L-1

    return imgout


# Streamlit Interface
st.title("Chapter 9: Image Processing Tasks")

# Dropdown menu for selecting functionality
chuong_9_item = st.sidebar.selectbox(
    "Các mục của chương 9", 
    (
        "9.1 Đếm thành phần liên thông", 
        "9.2 Đếm số lượng hạt gạo"
    )
)

# Image upload in the sidebar
uploaded_file = st.sidebar.file_uploader("Tải lên một hình ảnh", type=["bmp", "png", "jpg", "jpeg", "tif"])

# Create two columns for original and processed images
col1, col2 = st.columns(2)
imgin_frame = col1.empty()
imgout_frame = col2.empty()

col1.header("Ảnh gốc")
col2.header("Ảnh sau xử lý")

if uploaded_file is not None:
    # Display original image
    imgin = Image.open(uploaded_file)
    imgin_frame.image(imgin, caption="Ảnh gốc", use_container_width=True)

    # Convert image to numpy array
    img_array = np.array(imgin)

    # Convert to grayscale if the image is not already
    if len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

    # Add a button to process the image
    if st.button('Xử lý'):
        # Process based on selected functionality
        if "9.1 Đếm thành phần liên thông" in chuong_9_item:
            # st.header("Đếm thành phần liên thông")
            result = ConnectedComponents(img_array)
            imgout_frame.image(result, caption="Kết quả đếm thành phần liên thông", use_container_width=True)

        elif "9.2 Đếm số lượng hạt gạo" in chuong_9_item:
            # st.header("Đếm số lượng hạt gạo")
            result = RemoveSmallRice(img_array)
            imgout_frame.image(result, caption="Kết quả đếm số lượng hạt gạo", use_container_width=True)

            # Đếm số lượng hạt gạo
            dem, _ = cv2.connectedComponents(result, None)
            st.write(f"Số lượng hạt gạo: {dem - 1}")