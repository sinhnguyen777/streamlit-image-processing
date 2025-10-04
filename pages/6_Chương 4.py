import streamlit as st
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

# Sử dụng các hàm từ chapter4.py
L = 256

def Spectrum(imgin):
    M, N = imgin.shape
    # Bước 1 và 2: Tạo ảnh có kích thước PxQ
    P = cv2.getOptimalDFTSize(M)
    Q = cv2.getOptimalDFTSize(N)
    fp = np.zeros((P,Q), np.float32)
    fp[:M,:N] = 1.0*imgin/(L-1)

    # Bước 3: Nhân fp với (-1)^(x+y)
    for x in range(0, M):
        for y in range(0, N):
            if (x+y) % 2 == 1:
                fp[x,y] = -fp[x,y]

    # Bước 4: Tính biến đổi Fourier thuận DFT
    F = cv2.dft(fp, flags = cv2.DFT_COMPLEX_OUTPUT)
    FR = F[:,:,0]
    FI = F[:,:,1]

    # Tính phổ
    S = np.sqrt(FR**2 + FI**2)
    S = np.clip(S, 0, L-1)
    imgout = S.astype(np.uint8)
    return imgout

def HighpassFilter(imgin, D0=30, type="ideal"):
    M, N = imgin.shape
    # Bước 1 và 2: Tạo ảnh có kích thước PxQ
    P = cv2.getOptimalDFTSize(M)
    Q = cv2.getOptimalDFTSize(N)
    fp = np.zeros((P,Q), np.float32)
    fp[:M,:N] = 1.0*imgin

    # Bước 3: Nhân fp với (-1)^(x+y)
    for x in range(0, M):
        for y in range(0, N):
            if (x+y) % 2 == 1:
                fp[x,y] = -fp[x,y]

    # Bước 4: Tính biến đổi Fourier thuận DFT
    F = cv2.dft(fp, flags = cv2.DFT_COMPLEX_OUTPUT)
    
    # Bước 5: Tạo bộ lọc H
    H = np.ones((P,Q,2), np.float32)
    H[:,:,1] = 0.0  # Phần ảo = 0
    u0 = P//2
    v0 = Q//2
    
    # Tạo bộ lọc cao thông
    for u in range(P):
        for v in range(Q):
            Duv = np.sqrt((u - u0)**2 + (v - v0)**2)
            if type == "ideal":
                # Bộ lọc lý tưởng
                if Duv <= D0:
                    H[u,v,0] = 0  # Phần thực = 0
            elif type == "butterworth":
                # Bộ lọc Butterworth bậc 2
                n = 2  # Bậc của bộ lọc
                H[u,v,0] = 1 / (1 + (D0/max(Duv, 0.001))**(2*n))
            elif type == "gaussian":
                # Bộ lọc Gaussian
                H[u,v,0] = 1 - np.exp(-(Duv**2)/(2*(D0**2)))

    # Bước 6: Nhân G(u,v) = F(u,v)*H(u,v)
    G = cv2.mulSpectrums(F, H, flags = cv2.DFT_ROWS)

    # Bước 7: IDFT
    g = cv2.idft(G, flags = cv2.DFT_SCALE)

    # Bước 8: Lấy lại kích thước ban đầu là MxN, lấy phần thực, nhân (-1)^(x+y)
    gR = g[:M,:N,0]
    for x in range(0, M):
        for y in range(0, N):
            if (x+y) % 2 == 1:
                gR[x,y] = -gR[x,y]
                
    gR = np.clip(gR, 0, L-1)
    imgout = gR.astype(np.uint8)
    return imgout

def CreateNotchFilter(P, Q):
    H = np.ones((P,Q,2), np.float32)
    H[:,:,1] = 0.0

    u1 = 45; v1 = 58
    u2 = 86; v2 = 58
    u3 = 41; v3 = 119
    u4 = 83; v4 = 119

    u5 = P-u1; v5 = Q-v1
    u6 = P-u2; v6 = Q-v2
    u7 = P-u3; v7 = Q-v3
    u8 = P-u4; v8 = Q-v4

    D0 = 15
    for u in range(0, P):
        for v in range(0, Q):
            # u1, v1
            Duv = np.sqrt((1.0*u-u1)**2 + (1.0*v-v1)**2)
            if Duv <= D0:
                H[u,v,0] = 0.0
            
            # u2, v2
            Duv = np.sqrt((1.0*u-u2)**2 + (1.0*v-v2)**2)
            if Duv <= D0:
                H[u,v,0] = 0.0

            # u3, v3
            Duv = np.sqrt((1.0*u-u3)**2 + (1.0*v-v3)**2)
            if Duv <= D0:
                H[u,v,0] = 0.0

            # u4, v4
            Duv = np.sqrt((1.0*u-u4)**2 + (1.0*v-v4)**2)
            if Duv <= D0:
                H[u,v,0] = 0.0

            # u5, v5
            Duv = np.sqrt((1.0*u-u5)**2 + (1.0*v-v5)**2)
            if Duv <= D0:
                H[u,v,0] = 0.0

            # u6, v6
            Duv = np.sqrt((1.0*u-u6)**2 + (1.0*v-v6)**2)
            if Duv <= D0:
                H[u,v,0] = 0.0

            # u7, v7
            Duv = np.sqrt((1.0*u-u7)**2 + (1.0*v-v7)**2)
            if Duv <= D0:
                H[u,v,0] = 0.0

            # u8, v8
            Duv = np.sqrt((1.0*u-u8)**2 + (1.0*v-v8)**2)
            if Duv <= D0:
                H[u,v,0] = 0.0
    return H

def DrawNotchFilter(imgin):
    M, N = imgin.shape
    P = cv2.getOptimalDFTSize(M)
    Q = cv2.getOptimalDFTSize(N)
    H = CreateNotchFilter(P, Q)
    HR = H[:,:,0]*(L-1)
    imgout = HR.astype(np.uint8)
    return imgout

def RemoveMoireSimple(imgin):
    M, N = imgin.shape
    # Bước 1 và 2: Tạo ảnh có kích thước PxQ
    P = cv2.getOptimalDFTSize(M)
    Q = cv2.getOptimalDFTSize(N)
    fp = np.zeros((P,Q), np.float32)
    fp[:M,:N] = 1.0*imgin

    # Bước 3: Nhân fp với (-1)^(x+y)
    for x in range(0, M):
        for y in range(0, N):
            if (x+y) % 2 == 1:
                fp[x,y] = -fp[x,y]

    # Bước 4: Tính biến đổi Fourier thuận DFT
    F = cv2.dft(fp, flags = cv2.DFT_COMPLEX_OUTPUT)

    # Bước 5: Tạo bộ lọc H
    H = CreateNotchFilter(P, Q)

    # Bước 6: Nhân G(u,v) = F(u,v)*H(u,v)
    # Lọc trong miền tần số là bước 6
    G = cv2.mulSpectrums(F, H, flags = cv2.DFT_ROWS)

    # Bước 7: IDFT
    g = cv2.idft(G, flags = cv2.DFT_SCALE)

    # Bước 8: Lấy lại kích thước ban đầu là MxN, lấy phần thực, nhân (-1)^(x+y)
    gR = g[:M,:N,0]
    for x in range(0, M):
        for y in range(0, N):
            if (x+y) % 2 == 1:
                gR[x,y] = -gR[x,y]
    gR = np.clip(gR, 0, L-1)
    imgout = gR.astype(np.uint8)
    return imgout

# Giao diện người dùng Streamlit
st.title("Chương 4: Xử lý ảnh trong miền tần số")

# Menu chọn chức năng
chuong_4_item = st.sidebar.selectbox(
    "Các chức năng của Chương 4",
    (
        "4.1 Spectrum",
        "4.2 Lọc trong miền tần số - Highpass filter",
        "4.3 Vẽ bộ lọc Notch Reject",
        "4.4 Xóa nhiễu Moire"
    )
)

# Hiển thị giới thiệu về chức năng
st.sidebar.markdown("### Giới thiệu về chức năng")
if "4.1 Spectrum" in chuong_4_item:
    st.sidebar.info("Hiển thị phổ tần số của ảnh sau khi áp dụng biến đổi Fourier.")
elif "4.2 Lọc trong miền tần số" in chuong_4_item:
    st.sidebar.info("Áp dụng bộ lọc trong miền tần số để nhấn mạnh các chi tiết có tần số cao (contour, cạnh).")
elif "4.3 Vẽ bộ lọc Notch" in chuong_4_item:
    st.sidebar.info("Hiển thị bộ lọc Notch Reject được sử dụng để loại bỏ các tần số cụ thể gây nhiễu trong ảnh.")
elif "4.4 Xóa nhiễu Moire" in chuong_4_item:
    st.sidebar.info("Xóa hiệu ứng Moire (nhiễu dạng lưới, vân) trong ảnh bằng bộ lọc Notch Reject trong miền tần số.")

# Tạo layout hiển thị ảnh
col1, col2 = st.columns(2)
with col1:
    st.header("Ảnh gốc")
    imgin_place = st.empty()
    
with col2:
    st.header("Ảnh kết quả")
    imgout_place = st.empty()

# Xử lý tùy theo chức năng được chọn
if "4.1 Spectrum" in chuong_4_item:
    # Tải ảnh lên
    img_file_buffer = st.sidebar.file_uploader("Tải lên ảnh", type=["bmp", "jpg", "png", "jpeg", "tif"])
    
    if img_file_buffer is not None:
        # Hiển thị ảnh gốc
        image = Image.open(img_file_buffer)
        imgin_place.image(image)
        
        if st.button("Hiển thị phổ tần số"):
            # Chuyển thành ảnh grayscale và xử lý
            imgin = np.array(image.convert('L'))
            imgout = Spectrum(imgin)
            
            # Hiển thị ảnh kết quả
            imgout_place.image(imgout, caption="Phổ tần số của ảnh")
            
            # Hiển thị thông tin phổ tần số
            st.markdown("""
            **Giải thích:**
            - Phổ tần số hiển thị các thành phần tần số của ảnh
            - Điểm sáng ở trung tâm thể hiện các thành phần tần số thấp (DC component)
            - Các điểm sáng xa trung tâm thể hiện các thành phần tần số cao (chi tiết, cạnh)
            """)

elif "4.2 Lọc trong miền tần số" in chuong_4_item:
    # Tải ảnh lên
    img_file_buffer = st.sidebar.file_uploader("Tải lên ảnh", type=["bmp", "jpg", "png", "jpeg", "tif"])
    
    if img_file_buffer is not None:
        # Hiển thị ảnh gốc
        image = Image.open(img_file_buffer)
        imgin_place.image(image)
        
        # Các tùy chọn cho bộ lọc
        filter_type = st.sidebar.selectbox("Loại bộ lọc", ["ideal", "butterworth", "gaussian"])
        cutoff_freq = st.sidebar.slider("Tần số cắt (D0)", 5, 100, 30)
        
        if st.button("Áp dụng bộ lọc cao thông"):
            # Chuyển thành ảnh grayscale và xử lý
            imgin = np.array(image.convert('L'))
            imgout = HighpassFilter(imgin, D0=cutoff_freq, type=filter_type)
            
            # Hiển thị ảnh kết quả
            imgout_place.image(imgout, caption=f"Ảnh sau khi áp dụng bộ lọc cao thông {filter_type}")
            
            # Hiển thị thông tin về bộ lọc
            st.markdown(f"""
            **Thông tin bộ lọc:**
            - Loại: {filter_type.capitalize()}
            - Tần số cắt (D0): {cutoff_freq}
            - Tác dụng: Làm nổi bật các chi tiết có tần số cao như cạnh, đường viền
            """)

elif "4.3 Vẽ bộ lọc Notch" in chuong_4_item:
    # Sử dụng ảnh mẫu
    st.sidebar.write("Bấm vào nút để hiển thị bộ lọc Notch Reject")
    
    if st.button("Hiển thị bộ lọc Notch Reject"):
        # Tạo ảnh giả để lấy kích thước
        dummy_image = np.zeros((256, 256), dtype=np.uint8)
        imgout = DrawNotchFilter(dummy_image)
        
        # Hiển thị bộ lọc
        imgout_place.image(imgout, caption="Bộ lọc Notch Reject")
        
        # Hiển thị thông tin về bộ lọc
        st.markdown("""
        **Giải thích:**
        - Bộ lọc Notch Reject được thiết kế để loại bỏ các nhiễu có tần số cụ thể
        - Các vùng đen thể hiện các tần số bị triệt tiêu (reject)
        - Các vùng trắng thể hiện các tần số được giữ nguyên
        - Cặp đối xứng qua tâm là do tính chất của phổ Fourier
        """)
        
        # Hiển thị vị trí của các Notch
        st.write("Vị trí các notch (u,v):")
        st.write("(45,58), (86,58), (41,119), (83,119) và các điểm đối xứng")
        st.write("Bán kính notch (D0): 15")

elif "4.4 Xóa nhiễu Moire" in chuong_4_item:
    # Hiển thị các ảnh có sẵn
    st.sidebar.write("Chọn ảnh nhiễu Moire từ thư mục data/chuong4")
    image_options = ["1.png", "2.png", "3.png"]
    selected_image = st.sidebar.selectbox("Chọn ảnh", image_options)
    
    # Đọc ảnh từ thư mục data
    image_path = f"data/chuong4/{selected_image}"
    try:
        # Hiển thị ảnh gốc
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            st.error(f"Không thể đọc ảnh từ đường dẫn {image_path}")
        else:
            imgin_place.image(image, caption="Ảnh nhiễu Moire gốc")
            
            if st.button("Xóa nhiễu Moire"):
                # Xử lý ảnh
                imgout = RemoveMoireSimple(image)
                
                # Hiển thị ảnh kết quả
                imgout_place.image(imgout, caption="Ảnh sau khi xóa nhiễu Moire")
                
                # Hiển thị thông tin về phương pháp
                st.markdown("""
                **Giải thích phương pháp:**
                1. Chuyển ảnh sang miền tần số bằng DFT
                2. Áp dụng bộ lọc Notch Reject để loại bỏ các tần số gây nhiễu Moire
                3. Chuyển ngược về miền không gian bằng IDFT
                
                **Kết quả:**
                - Nhiễu Moire (vân lưới) được giảm đáng kể
                - Hình ảnh trở nên mịn và tự nhiên hơn
                """)
    except Exception as e:
        st.error(f"Lỗi khi xử lý ảnh: {e}")

# Thêm thông tin về chương trình
st.sidebar.markdown("---")
st.sidebar.info("""
### Giới thiệu về chương trình
Đây là phần mềm xử lý ảnh số trong miền tần số (Chương 4).
Thực hiện các kỹ thuật xử lý ảnh sử dụng biến đổi Fourier và các bộ lọc tần số.
""")