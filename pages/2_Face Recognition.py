import streamlit as st
import numpy as np
import cv2 as cv
import joblib

st.subheader('Nhận dạng khuôn mặt')
FRAME_WINDOW = st.image([])
cap = cv.VideoCapture(0)

if 'stop' not in st.session_state:
    st.session_state.stop = False
    stop = False

press = st.button('Stop')
if press:
    if st.session_state.stop == False:
        st.session_state.stop = True
        cap.release()
    else:
        st.session_state.stop = False

print('Trang thai nhan Stop', st.session_state.stop)

if 'frame_stop' not in st.session_state:
    frame_stop = cv.imread('stop.jpg')
    st.session_state.frame_stop = frame_stop
    print('Đã load stop.jpg')

if st.session_state.stop == True:
    FRAME_WINDOW.image(st.session_state.frame_stop, channels='BGR')


svc = joblib.load('svc.pkl')
mydict = ['haimy', 'hoangdat', 'maithanhphat', 'sinhnguyen', 'tiendung']

def visualize(input, faces, fps, thickness=2):
    if faces[1] is not None:
        for idx, face in enumerate(faces[1]):
            #print('Face {}, top-left coordinates: ({:.0f}, {:.0f}), box width: {:.0f}, box height {:.0f}, score: {:.2f}'.format(idx, face[0], face[1], face[2], face[3], face[-1]))

            coords = face[:-1].astype(np.int32)
            cv.rectangle(input, (coords[0], coords[1]), (coords[0]+coords[2], coords[1]+coords[3]), (0, 255, 0), thickness)
            cv.circle(input, (coords[4], coords[5]), 2, (255, 0, 0), thickness)
            cv.circle(input, (coords[6], coords[7]), 2, (0, 0, 255), thickness)
            cv.circle(input, (coords[8], coords[9]), 2, (0, 255, 0), thickness)
            cv.circle(input, (coords[10], coords[11]), 2, (255, 0, 255), thickness)
            cv.circle(input, (coords[12], coords[13]), 2, (0, 255, 255), thickness)
    cv.putText(input, 'FPS: {:.2f}'.format(fps), (1, 16), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


if __name__ == '__main__':
    detector = cv.FaceDetectorYN.create(
        'face_detection_yunet_2023mar.onnx',
        "",
        (320, 320),
        0.9,
        0.3,
        5000)
    
    recognizer = cv.FaceRecognizerSF.create(
    'face_recognition_sface_2021dec.onnx',"")

    tm = cv.TickMeter()

    frameWidth = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    frameHeight = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    detector.setInputSize([frameWidth, frameHeight])

    dem = 0
    while True:
        hasFrame, frame = cap.read()
        if not hasFrame:
            print('No frames grabbed!')
            break        # Inference
        tm.start()
        faces = detector.detect(frame) # faces is a tuple
        tm.stop()
        if faces[1] is not None:
            # Xử lý tất cả các khuôn mặt được phát hiện
            for i, face in enumerate(faces[1]):
                # Trích xuất đặc trưng khuôn mặt
                face_align = recognizer.alignCrop(frame, face)
                face_feature = recognizer.feature(face_align)
                  # Nhận dạng khuôn mặt
                test_predict = svc.predict(face_feature)
                
                # Kiểm tra xem mô hình có hỗ trợ predict_proba không
                has_proba = hasattr(svc, 'predict_proba')
                
                if has_proba:
                    # Nếu có hỗ trợ predict_proba, dùng nó để lấy xác suất
                    confidence_threshold = 0.6
                    probs = svc.predict_proba(face_feature)[0]
                    max_prob = np.max(probs)
                    
                    # Kiểm tra xem độ tin cậy có vượt ngưỡng không
                    if max_prob >= confidence_threshold:
                        result = mydict[test_predict[0]]
                        color = (0, 255, 0)  # Màu xanh lá cho khuôn mặt đã biết
                    else:
                        result = "Unknown"
                        color = (0, 0, 255)  # Màu đỏ cho khuôn mặt chưa biết
                    
                    # Hiển thị thêm độ tin cậy
                    result_text = f"{result} ({max_prob:.2f})"
                else:
                    # Nếu không hỗ trợ predict_proba, sử dụng phương pháp decision_function nếu có
                    if hasattr(svc, 'decision_function'):
                        confidence_threshold = 0.0  # Ngưỡng cho decision_function thường là 0
                        decision_scores = svc.decision_function(face_feature)[0]
                        max_score = np.max(decision_scores)
                        
                        if max_score >= confidence_threshold:
                            result = mydict[test_predict[0]]
                            color = (0, 255, 0)
                        else:
                            result = "Unknown"
                            color = (0, 0, 255)
                        
                        # Hiển thị kèm theo điểm quyết định
                        result_text = f"{result} ({max_score:.2f})"
                    else:
                        # Nếu không có phương thức nào để lấy điểm tin cậy, chỉ hiển thị kết quả
                        result = mydict[test_predict[0]]
                        color = (0, 255, 0)
                        result_text = result
                
                # Lấy tọa độ khuôn mặt để hiển thị nhãn
                coords = face[:-1].astype(np.int32)
                x, y = coords[0], coords[1]  # Vị trí góc trên bên trái
                
                # Hiển thị tên người phía trên khuôn mặt
                cv.putText(frame, result_text, (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Draw results on the input image
        visualize(frame, faces, tm.getFPS())

        # Visualize results
        FRAME_WINDOW.image(frame, channels='BGR')
    cv.destroyAllWindows()
