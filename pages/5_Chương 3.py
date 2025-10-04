import streamlit as st
import numpy as np
from PIL import Image
import cv2

L = 256

def Negative(imgin):
    # M là độ cao của ảnh 
    # N là độ rộng của ảnh
    # Ảnh là ma trận M hàng N cột (MxN)
    M, N = imgin.shape
    imgout = np.zeros((M,N), np.uint8)
    # Quét ảnh
    for x in range(0, M):
        for y in range(0, N):
            r = imgin[x,y]
            s = L-1-r
            imgout[x,y] = np.uint8(s)
    return imgout

def NegativeColor(imgin):
    # C: Channel: là 3 cho ảnh màu
    M, N, C = imgin.shape
    imgout = np.zeros((M,N,C), np.uint8)
    for x in range(0, M):
        for y in range(0, N):
            # Ảnh màu của opencv là BGR
            # Ảnh màu của pillow là RGB
            # Pillow là thư viện ảnh của python
            b = imgin[x,y,0]
            b = L-1-b

            g = imgin[x,y,1]
            g = L-1-g

            r = imgin[x,y,2]
            r = L-1-r

            imgout[x,y,0] = np.uint8(b)
            imgout[x,y,1] = np.uint8(g)
            imgout[x,y,2] = np.uint8(r)
    return imgout

def Logarit(imgin):
    M, N = imgin.shape
    imgout = np.zeros((M,N), np.uint8)
    c = (L-1.0)/np.log(1.0*L)
    for x in range(0, M):
        for y in range(0, N):
            r = imgin[x,y]
            if r == 0:
                r = 1
            s = c*np.log(1.0 + r)
            imgout[x,y] = np.uint8(s)
    return imgout

def Power(imgin):
    M, N = imgin.shape
    imgout = np.zeros((M,N), np.uint8)
    gamma = 5.0
    c = np.power(L-1.0,1-gamma)
    for x in range(0, M):
        for y in range(0, N):
            r = imgin[x,y]
            if r == 0:
                r = 1
            s = c*np.power(1.0*r, gamma)
            imgout[x,y] = np.uint8(s)
    return imgout

def PiecewiseLine(imgin):
    M, N = imgin.shape
    imgout = np.zeros((M,N), np.uint8)
    rmin, rmax, _, _ = cv2.minMaxLoc(imgin)
    r1 = rmin
    s1 = 0
    r2 = rmax
    s2 = L-1
    for x in range(0, M):
        for y in range(0, N):
            r = imgin[x,y]
            # Đoạn I
            if r < r1:
                s = 1.0*s1/r1*r
            # Đoạn II
            elif r < r2:
                s = 1.0*(s2-s1)/(r2-r1)*(r-r1) + s1
            # Đoạn III
            else:
                s = 1.0*(L-1-s2)/(L-1-r2)*(r-r2) + s2
            imgout[x,y] = np.uint8(s)    
    return imgout

def Histogram(imgin):
    M, N = imgin.shape
    imgout = np.zeros((M,L,3), np.uint8) + np.uint8(255)
    h = np.zeros(L, np.int32)
    for x in range(0, M):
        for y in range(0, N):
            r = imgin[x,y]
            h[r] = h[r] + 1
    p = 1.0*h/(M*N)
    scale = 3000
    for r in range(0, L):
        cv2.line(imgout, (r, M-1), (r, M-1-np.int32(scale*p[r])), (255,0,0))
    return imgout

def HistEqual(imgin):
    if imgin.ndim == 3:
        imgin = cv2.cvtColor(imgin, cv2.COLOR_BGR2GRAY)
    M, N = imgin.shape
    imgout = np.zeros((M,N), np.uint8)
    h = np.zeros(L, np.int32)
    for x in range(0, M):
        for y in range(0, N):
            r = imgin[x,y]
            h[r] = h[r] + 1
    p = 1.0*h/(M*N)

    s = np.zeros(L, np.float64)
    for k in range(0, L):
        for j in range(0, k+1):
            s[k] = s[k] + p[j]
    
    for x in range(0, M):
        for y in range(0, N):
            r = imgin[x,y]
            imgout[x,y] = np.uint8((L-1)*s[r])
    return imgout


def HistEqualColor(imgin):
    # Tách ảnh màu thành 3 kênh B, G, R
    B, G, R = cv2.split(imgin)
    
    # Cân bằng histogram cho từng kênh
    B_eq = cv2.equalizeHist(B)
    G_eq = cv2.equalizeHist(G)
    R_eq = cv2.equalizeHist(R)
    
    # Ghép 3 kênh lại với nhau
    imgout = cv2.merge((B_eq, G_eq, R_eq))
    
    return imgout

def LocalHist(imgin):
    M, N = imgin.shape
    imgout = np.zeros((M,N), np.uint8)
    m = 3
    n = 3
    a = m // 2
    b = n // 2
    for x in range(a, M-a):
        for y in range(b, N-b):
            w = imgin[x-a:x+a+1, y-b:y+b+1]
            w = cv2.equalizeHist(w)
            imgout[x,y] = w[a,b]
    return imgout

def HistStat(imgin):
    M, N = imgin.shape
    imgout = np.zeros((M,N), np.uint8)
    
    mean, stddev = cv2.meanStdDev(imgin)
    mG = mean[0,0]
    sigmaG = stddev[0,0]

    m = 3
    n = 3
    a = m // 2
    b = n // 2

    C = 22.8
    k0 = 0.0
    k1 = 0.1
    k2 = 0.0
    k3 = 0.1

    for x in range(a, M-a):
        for y in range(b, N-b):
            w = imgin[x-a:x+a+1, y-b:y+b+1]
            mean, stddev = cv2.meanStdDev(w)
            msxy = mean[0,0]
            sigmasxy = stddev[0,0]
            if (k0*mG <= msxy <= k1*mG) and (k2*sigmaG <= sigmasxy <= k3*sigmaG):
                imgout[x,y] = np.uint8(C*imgin[x,y])
            else:
                imgout[x,y] = imgin[x,y]
    return imgout

def BoxFilter(imgin):
    # Lọc trung bình với kernel 5x5
    kernel = np.ones((5, 5), np.float32) / 25
    imgout = cv2.filter2D(imgin, -1, kernel)
    return imgout

def GaussianFilter(imgin):
    # Lọc Gaussian với kernel 5x5, sigma=1.0
    imgout = cv2.GaussianBlur(imgin, (5, 5), 1.0)
    return imgout

def Threshold(imgin):
    # Áp dụng phân ngưỡng với giá trị ngưỡng là 127
    _, imgout = cv2.threshold(imgin, 127, 255, cv2.THRESH_BINARY)
    return imgout

def MedianFilter(imgin):
    # Lọc trung vị với cửa sổ 5x5
    imgout = cv2.medianBlur(imgin, 5)
    return imgout

def Sharp(imgin):
    w = np.array([[1, 1, 1],[1, -8, 1],[1, 1, 1]], np.float32)
    Laplacian = cv2.filter2D(imgin, cv2.CV_32FC1, w)
    imgout = imgin - Laplacian
    imgout = np.clip(imgout, 0, L-1)
    imgout = imgout.astype(np.uint8)
    return imgout

def Gradient(imgin):
    Sobel_x = np.array([[1, 2, 1],[0, 0, 0],[-1,-2,-1]], np.float32)
    Sobel_y = np.array([[-1, 0, 1],[-2, 0, 2],[-1, 0, 1]], np.float32)
    gx = cv2.filter2D(imgin, cv2.CV_32FC1, Sobel_x)
    gy = cv2.filter2D(imgin, cv2.CV_32FC1, Sobel_y)
    imgout = abs(gx) + abs(gy)

    imgout = np.clip(imgout, 0, L-1)
    imgout = imgout.astype(np.uint8)

    return imgout


# Làm giao diện web bắt đầu từ đây
st.title("Chương 3: Xử lý điểm ảnh và lọc không gian")
col1, col2 = st.columns(2)
imgin_frame = col1.empty()
imgout_frame = col2.empty()

col1.header("Ảnh gốc")
col2.header("Ảnh sau xử lý")

# Danh sách các kỹ thuật xử lý ảnh theo yêu cầu
chuong_3_item = st.sidebar.selectbox(
    "Các mục của chương 3", 
    (
        "3.1 Làm âm ảnh (Negative)", 
        "3.2 Logarit ảnh",
        "3.3 Lũy thừa ảnh",
        "3.4 Biến đổi tuyến tính từng phần",
        "3.5 Histogram",
        "3.6 Cân bằng Histogram",
        "3.7 Cân bằng Histogram của ảnh màu",
        "3.8 Local Histogram",
        "3.9 Thống kê histogram",
        "3.10 Lọc box",
        "3.11 Lọc Gauss",
        "3.12 Phân ngưỡng",
        "3.13 Lọc median",
        "3.14 Sharpen",
        "3.15 Gradient"
    )
)

img_file_buffer = st.sidebar.file_uploader("Tải lên một hình ảnh", type=["bmp", "png", "jpg", "jpeg", "tif"])

# Hiển thị thông tin về chức năng đang được chọn
st.sidebar.markdown("### Giới thiệu về kỹ thuật")
if "3.1 Làm âm ảnh" in chuong_3_item:
    st.sidebar.info("Kỹ thuật âm bản đảo ngược giá trị pixel, giống như phim âm bản trong nhiếp ảnh truyền thống.")
elif "3.2 Logarit ảnh" in chuong_3_item:
    st.sidebar.info("Biến đổi logarit làm tăng giá trị của các pixel tối và nén các giá trị sáng, giúp hiển thị chi tiết trong vùng tối.")
elif "3.3 Lũy thừa ảnh" in chuong_3_item:
    st.sidebar.info("Biến đổi lũy thừa (gamma) điều chỉnh độ sáng và độ tương phản của ảnh.")
elif "3.4 Biến đổi tuyến tính" in chuong_3_item:
    st.sidebar.info("Biến đổi tuyến tính từng phần áp dụng các hàm tuyến tính khác nhau cho các dải giá trị pixel khác nhau.")
elif "3.5 Histogram" in chuong_3_item:
    st.sidebar.info("Hiển thị biểu đồ phân phối mức xám trong ảnh.")
elif "3.6 Cân bằng Histogram" in chuong_3_item:
    st.sidebar.info("Cân bằng histogram giúp tăng độ tương phản của ảnh bằng cách phân phối đều các mức xám.")
elif "3.7 Cân bằng Histogram của ảnh màu" in chuong_3_item:
    st.sidebar.info("Cân bằng histogram cho từng kênh màu (R,G,B) của ảnh màu.")
elif "3.8 Local Histogram" in chuong_3_item:
    st.sidebar.info("Cân bằng histogram cục bộ xử lý từng vùng nhỏ trong ảnh, giúp tăng chi tiết cục bộ.")
elif "3.9 Thống kê histogram" in chuong_3_item:
    st.sidebar.info("Phân tích thống kê histogram để cải thiện hình ảnh dựa trên các tham số thống kê.")
elif "3.10 Lọc box" in chuong_3_item:
    st.sidebar.info("Bộ lọc hộp (Box filter) làm mịn ảnh bằng cách tính trung bình các pixel lân cận.")
elif "3.11 Lọc Gauss" in chuong_3_item:
    st.sidebar.info("Bộ lọc Gaussian làm mịn ảnh với trọng số Gaussian, giảm nhiễu hiệu quả hơn so với box filter.")
elif "3.12 Phân ngưỡng" in chuong_3_item:
    st.sidebar.info("Phân ngưỡng chuyển ảnh thành ảnh nhị phân (đen trắng) dựa trên giá trị ngưỡng.")
elif "3.13 Lọc median" in chuong_3_item:
    st.sidebar.info("Bộ lọc trung vị hiệu quả trong việc loại bỏ nhiễu đột biến (salt-and-pepper) mà vẫn giữ được chi tiết cạnh.")
elif "3.14 Sharpen" in chuong_3_item:
    st.sidebar.info("Kỹ thuật làm sắc nét tăng cường chi tiết và cạnh trong ảnh.")
elif "3.15 Gradient" in chuong_3_item:
    st.sidebar.info("Phát hiện cạnh sử dụng gradient, thường dùng toán tử Sobel.")

if img_file_buffer is not None:
    # Hiển thị ảnh gốc
    imgin = Image.open(img_file_buffer)
    imgin_frame.image(imgin)
    
    # Xử lý ảnh khi nhấn nút
    if st.button('Xử lý'):
        imgin = np.array(imgin)
        is_color = len(imgin.shape) == 3 and imgin.shape[2] == 3
        
        # Áp dụng phương pháp xử lý tương ứng
        if "3.1 Làm âm ảnh" in chuong_3_item:
            if is_color:
                imgout = NegativeColor(imgin)
            else:
                imgout = Negative(imgin)
                
        elif "3.2 Logarit ảnh" in chuong_3_item:
            if is_color:
                # Xử lý từng kênh màu
                b, g, r = cv2.split(imgin)
                b_out = Logarit(b)
                g_out = Logarit(g)
                r_out = Logarit(r)
                imgout = cv2.merge((b_out, g_out, r_out))
            else:
                imgout = Logarit(imgin)
                
        elif "3.3 Lũy thừa ảnh" in chuong_3_item:
            if is_color:
                # Xử lý từng kênh màu
                b, g, r = cv2.split(imgin)
                b_out = Power(b)
                g_out = Power(g)
                r_out = Power(r)
                imgout = cv2.merge((b_out, g_out, r_out))
            else:
                imgout = Power(imgin)
                
        elif "3.4 Biến đổi tuyến tính từng phần" in chuong_3_item:
            if is_color:
                # Xử lý từng kênh màu
                b, g, r = cv2.split(imgin)
                b_out = PiecewiseLine(b)
                g_out = PiecewiseLine(g)
                r_out = PiecewiseLine(r)
                imgout = cv2.merge((b_out, g_out, r_out))
            else:
                imgout = PiecewiseLine(imgin)
                
        elif "3.5 Histogram" in chuong_3_item:
            if is_color:
                # Chuyển ảnh màu sang ảnh xám để hiển thị histogram
                gray = cv2.cvtColor(imgin, cv2.COLOR_BGR2GRAY) if is_color else imgin
                imgout = Histogram(gray)
            else:
                imgout = Histogram(imgin)
                
        elif "3.6 Cân bằng Histogram" in chuong_3_item:
            if is_color:
                # Chuyển ảnh màu sang ảnh xám để cân bằng histogram
                gray = cv2.cvtColor(imgin, cv2.COLOR_BGR2GRAY)
                imgout = HistEqual(gray)
            else:
                imgout = HistEqual(imgin)
                
        elif "3.7 Cân bằng Histogram của ảnh màu" in chuong_3_item:
            if is_color:
                imgout = HistEqualColor(imgin)
            else:
                imgout = HistEqual(imgin)
                
        elif "3.8 Local Histogram" in chuong_3_item:
            if is_color:
                # Xử lý từng kênh màu
                b, g, r = cv2.split(imgin)
                b_out = LocalHist(b)
                g_out = LocalHist(g)
                r_out = LocalHist(r)
                imgout = cv2.merge((b_out, g_out, r_out))
            else:
                imgout = LocalHist(imgin)
                
        elif "3.9 Thống kê histogram" in chuong_3_item:
            if is_color:
                # Chuyển ảnh màu sang ảnh xám
                gray = cv2.cvtColor(imgin, cv2.COLOR_BGR2GRAY)
                imgout = HistStat(gray)
            else:
                imgout = HistStat(imgin)
                
        elif "3.10 Lọc box" in chuong_3_item:
            if is_color:
                imgout = BoxFilter(imgin)
            else:
                imgout = BoxFilter(imgin)
                
        elif "3.11 Lọc Gauss" in chuong_3_item:
            if is_color:
                imgout = GaussianFilter(imgin)
            else:
                imgout = GaussianFilter(imgin)
                
        elif "3.12 Phân ngưỡng" in chuong_3_item:
            if is_color:
                # Chuyển ảnh màu sang ảnh xám để phân ngưỡng
                gray = cv2.cvtColor(imgin, cv2.COLOR_BGR2GRAY)
                imgout = Threshold(gray)
            else:
                imgout = Threshold(imgin)
                
        elif "3.13 Lọc median" in chuong_3_item:
            if is_color:
                imgout = MedianFilter(imgin)
            else:
                imgout = MedianFilter(imgin)
                
        elif "3.14 Sharpen" in chuong_3_item:
            if is_color:
                # Xử lý từng kênh màu
                b, g, r = cv2.split(imgin)
                b_out = Sharp(b)
                g_out = Sharp(g)
                r_out = Sharp(r)
                imgout = cv2.merge((b_out, g_out, r_out))
            else:
                imgout = Sharp(imgin)
                
        elif "3.15 Gradient" in chuong_3_item:
            if is_color:
                # Chuyển ảnh màu sang ảnh xám để tính gradient
                gray = cv2.cvtColor(imgin, cv2.COLOR_BGR2GRAY)
                imgout = Gradient(gray)
            else:
                imgout = Gradient(imgin)
        
        # Hiển thị ảnh kết quả
        if len(imgout.shape) == 3 and imgout.shape[2] == 3:
            imgout_frame.image(imgout, channels="BGR")
        else:
            imgout_frame.image(imgout)

    # Thêm nút để tải ảnh đã xử lý
    if st.sidebar.button('Lưu ảnh kết quả'):
        st.sidebar.warning("Chức năng lưu ảnh chưa được triển khai. Bạn có thể chụp màn hình để lưu kết quả.")
