import streamlit as st
import numpy as np
import tensorflow as tf
import tempfile
import os
import cv2
import mediapipe as mp
from scipy.interpolate import interp1d
import time
import json

# --- CẤU HÌNH TRANG ---
st.set_page_config(page_title="VSL Prediction", layout="centered", page_icon="🤟")
st.title("🤟 NHẬN DIỆN NGÔN NGỮ KÝ HIỆU (VSL)")

# --- CẤU HÌNH MEDIAPIPE ---
mp_holistic = mp.solutions.holistic
N_UPPER_BODY_POSE_LANDMARKS = 25
N_HAND_LANDMARKS = 21


# ====================
# LOAD MODEL & CONFIG
# ====================
@st.cache_resource
def load_model():
    # [QUAN TRỌNG] Đổi đường dẫn thành file .h5 bạn đã train
    model_path = 'Models/action.h5'
    if not os.path.exists(model_path):
        st.error(f"Không tìm thấy file model tại: {model_path}")
        return None
    return tf.keras.models.load_model(model_path)


@st.cache_data
def load_label_map():
    map_path = 'Logs/label_map.json'
    if not os.path.exists(map_path):
        st.error(f"Không tìm thấy file nhãn tại: {map_path}")
        return {}, {}

    with open(map_path, 'r', encoding='utf-8') as f:
        label_map = json.load(f)
    inv_label_map = {v: k for k, v in label_map.items()}
    return label_map, inv_label_map


# Load tài nguyên
model = load_model()
label_map, inv_label_map = load_label_map()


# ====================
# HÀM XỬ LÝ
# ====================
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def extract_keypoints(results):
    pose_kps = np.zeros((N_UPPER_BODY_POSE_LANDMARKS, 3))
    left_hand_kps = np.zeros((N_HAND_LANDMARKS, 3))
    right_hand_kps = np.zeros((N_HAND_LANDMARKS, 3))

    # Lấy 25 điểm pose đầu tiên (như lúc train)
    if results.pose_landmarks:
        pose_data = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark])
        if len(pose_data) >= N_UPPER_BODY_POSE_LANDMARKS:
            pose_kps = pose_data[:N_UPPER_BODY_POSE_LANDMARKS]

    if results.left_hand_landmarks:
        left_hand_kps = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark])
    if results.right_hand_landmarks:
        right_hand_kps = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark])

    return np.concatenate([pose_kps.flatten(), left_hand_kps.flatten(), right_hand_kps.flatten()])


def interpolate_keypoints(keypoints_sequence, target_len=60):
    if not keypoints_sequence or len(keypoints_sequence) == 0:
        return None

    # [FIX] Tự động chọn linear nếu ít frame quá (tránh lỗi Cubic)
    kind_interp = 'linear' if len(keypoints_sequence) < 4 else 'cubic'

    original_times = np.linspace(0, 1, len(keypoints_sequence))
    target_times = np.linspace(0, 1, target_len)
    num_features = keypoints_sequence[0].shape[0]
    interpolated_sequence = np.zeros((target_len, num_features))

    for feature_idx in range(num_features):
        feature_values = [frame[feature_idx] for frame in keypoints_sequence]
        try:
            interpolator = interp1d(original_times, feature_values, kind=kind_interp, bounds_error=False,
                                    fill_value="extrapolate")
            interpolated_sequence[:, feature_idx] = interpolator(target_times)
        except Exception:
            return None

    return interpolated_sequence


def process_video_file(video_path, holistic):
    sequence = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Lấy mẫu tối đa 100 frame để không bị quá tải
    step = max(1, total_frames // 100)

    progress_bar = st.progress(0)

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        progress_bar.progress(min(current_pos / total_frames, 1.0))

        if current_pos % step != 0: continue

        try:
            image, results = mediapipe_detection(frame, holistic)
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
        except Exception:
            continue

    cap.release()
    progress_bar.empty()
    return sequence


def process_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Không thể bật Webcam!")
        return None

    st.info("⌛ Chuẩn bị... (Hãy đứng cách cam khoảng 1-2m)")
    time.sleep(2)

    st.warning("🎥 ĐANG GHI HÌNH (4 Giây)... Hãy thực hiện động tác!")

    sequence = []
    start_time = time.time()
    frame_placeholder = st.empty()

    # Khởi tạo model riêng cho luồng webcam để mượt hơn
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret: break

            elapsed = time.time() - start_time
            if elapsed > 4: break  # Dừng sau 4 giây

            image, results = mediapipe_detection(frame, holistic)

            # Vẽ lên hình để người dùng thấy mình đang làm gì
            mp.solutions.drawing_utils.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp.solutions.drawing_utils.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            keypoints = extract_keypoints(results)
            sequence.append(keypoints)

            frame_placeholder.image(image, channels="BGR", caption=f"Recording... {4 - int(elapsed)}s")

    cap.release()
    frame_placeholder.empty()
    st.success("Đã ghi hình xong!")
    return sequence


# ====================
# GIAO DIỆN CHÍNH
# ====================
if model is None:
    st.warning("Vui lòng kiểm tra lại file model (action.h5) và khởi động lại.")
    st.stop()

input_mode = st.radio("Chọn nguồn đầu vào:", ["🎞️ Video có sẵn", "📷 Webcam trực tiếp"])
final_sequence = None

# Khởi tạo Holistic (dùng chung cho Video file)
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    if input_mode == "🎞️ Video có sẵn":
        uploaded_file = st.file_uploader("Tải lên video (.mp4, .avi)", type=["mp4", "avi"])
        if uploaded_file is not None:
            # Lưu file tạm
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            st.video(tmp_path)

            if st.button("🔍 Dự đoán Video này"):
                with st.spinner('Đang phân tích video...'):
                    final_sequence = process_video_file(tmp_path, holistic)

    elif input_mode == "📷 Webcam trực tiếp":
        st.write("Nhấn nút bên dưới để bắt đầu ghi hình 4 giây.")
        if st.button("🔴 Bắt đầu Ghi & Dự đoán"):
            final_sequence = process_webcam()

# ====================
# XỬ LÝ DỰ ĐOÁN
# ====================
if final_sequence is not None and len(final_sequence) > 0:
    # 1. Nội suy về chuẩn 60 frames
    kp_input = interpolate_keypoints(final_sequence)

    if kp_input is not None:
        # 2. Dự đoán
        try:
            result = model.predict(np.expand_dims(kp_input, axis=0))
            pred_idx = np.argmax(result, axis=1)[0]
            confidence = result[0][pred_idx]

            label_text = inv_label_map[pred_idx]

            # 3. Hiển thị kết quả đẹp
            st.divider()
            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric(label="Độ tin cậy", value=f"{confidence * 100:.1f}%")
            with col2:
                st.success(f"Kết quả: **{label_text.upper()}**")

        except Exception as e:
            st.error(f"Lỗi khi dự đoán: {e}")
    else:
        st.error("Video quá ngắn hoặc không tìm thấy người trong video!")
elif final_sequence is not None:
    st.error("Không tìm thấy dữ liệu khung xương (Pose/Hand) trong video.")