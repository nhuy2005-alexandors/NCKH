import os
import warnings

# Tắt log rác
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
from scipy.interpolate import interp1d
import random
import re
import concurrent.futures  # [MỚI] Thư viện xử lý đa nhân
import multiprocessing  # [MỚI] Để đếm số nhân CPU

# --- IMPORT MEDIAPIPE ---
import mediapipe as mp

mp_holistic = mp.solutions.holistic
# ------------------------

from augment_function import inter_hand_distance, scale_keypoints_sequence, \
    rotate_keypoints_sequence, translate_keypoints_sequence, time_stretch_keypoints_sequence

N_UPPER_BODY_POSE_LANDMARKS = 25
N_HAND_LANDMARKS = 21
N_TOTAL_LANDMARKS = N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS + N_HAND_LANDMARKS


def sanitize_folder_name(name):
    clean_name = re.sub(r'[<>:"/\\|?*]', '', str(name))
    return clean_name.strip()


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

    if results.pose_landmarks:
        for i in range(N_UPPER_BODY_POSE_LANDMARKS):
            if i < len(results.pose_landmarks.landmark):
                res = results.pose_landmarks.landmark[i]
                pose_kps[i] = [res.x, res.y, res.z]
    if results.left_hand_landmarks:
        left_hand_kps = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark])
    if results.right_hand_landmarks:
        right_hand_kps = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark])

    keypoints = np.concatenate([pose_kps, left_hand_kps, right_hand_kps])
    return keypoints.flatten()


def interpolate_keypoints(keypoints_sequence, target_len=60):
    if not keypoints_sequence or len(keypoints_sequence) == 0: return None
    original_times = np.linspace(0, 1, len(keypoints_sequence))
    target_times = np.linspace(0, 1, target_len)
    num_features = keypoints_sequence[0].shape[0]
    interpolated_sequence = np.zeros((target_len, num_features))
    kind_interp = 'linear' if len(keypoints_sequence) < 4 else 'cubic'

    for feature_idx in range(num_features):
        feature_values = [frame[feature_idx] for frame in keypoints_sequence]
        try:
            interpolator = interp1d(original_times, feature_values, kind=kind_interp, bounds_error=False,
                                    fill_value="extrapolate")
            interpolated_sequence[:, feature_idx] = interpolator(target_times)
        except Exception:
            return None
    return interpolated_sequence


def sequence_frames(video_path, holistic):
    sequence_frames_list = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // 100) if total_frames > 0 else 1

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step != 0: continue
        try:
            image, results = mediapipe_detection(frame, holistic)
            keypoints = extract_keypoints(results)
            if keypoints is not None: sequence_frames_list.append(keypoints)
        except Exception:
            continue
    cap.release()
    return sequence_frames_list


def create_action_folder(data_path, action):
    action_path = os.path.join(data_path, action)
    os.makedirs(action_path, exist_ok=True)
    return action_path


augmentations = [scale_keypoints_sequence, rotate_keypoints_sequence, translate_keypoints_sequence,
                 time_stretch_keypoints_sequence, inter_hand_distance]


def generate_augmented_samples(original_sequence, augmentation_functions, num_samples_to_generate,
                               max_augs_per_sample=3):
    generated_samples = []
    if not original_sequence: return generated_samples
    num_available_augs = len(augmentation_functions)
    for i in range(num_samples_to_generate):
        current_sequence = [kp.copy() if isinstance(kp, np.ndarray) else kp for kp in original_sequence]
        num_augs = random.randint(1, min(max_augs_per_sample, num_available_augs))
        selected_funcs = random.sample(augmentation_functions, num_augs)
        for func in selected_funcs:
            current_sequence = func(current_sequence)
            if not current_sequence or all(f is None for f in current_sequence): break
        if current_sequence and not all(f is None for f in current_sequence):
            generated_samples.append(current_sequence)
    return generated_samples


# --- [MỚI] HÀM XỬ LÝ 1 VIDEO (ĐÓNG GÓI ĐỂ CHẠY SONG SONG) ---
def process_single_video(args):
    row_data, label_map, DATA_PATH, video_folder = args
    action = row_data['LABEL']
    video_file = row_data['VIDEO']
    label = label_map[action]

    safe_action_name = sanitize_folder_name(action)
    action_path = os.path.join(DATA_PATH, safe_action_name)
    os.makedirs(action_path, exist_ok=True)  # Tạo folder nếu chưa có

    # Kiểm tra file video
    video_path = os.path.join(video_folder, video_file)
    if not os.path.exists(video_path):
        return 0  # Bỏ qua

    # Mỗi process phải tự khởi tạo model Holistic riêng (không dùng chung được)
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        frame_lists = sequence_frames(video_path, holistic)

    if not frame_lists:
        return 0

    # Lấy index hiện tại để lưu file
    # (Lưu ý: Trong đa luồng, việc đếm file có thể bị trùng nhẹ nhưng với logic này tạm chấp nhận được)
    idx = len([f for f in os.listdir(action_path) if f.endswith('.npz')])

    # Tăng cường dữ liệu (Số lượng 5 mẫu)
    NUM_AUGMENTATIONS = 5
    augmenteds = generate_augmented_samples(frame_lists, augmentations, NUM_AUGMENTATIONS, 5)
    augmenteds.append(frame_lists)

    count = 0
    for aug in augmenteds:
        seq = interpolate_keypoints(aug)
        if seq is not None:
            # Dùng thêm uuid hoặc random int để tránh trùng tên file tuyệt đối khi chạy song song
            unique_id = f"{idx}_{random.randint(1000, 9999)}"
            np.savez(os.path.join(action_path, f'{unique_id}.npz'), sequence=seq, label=label)
            idx += 1
            count += 1
    return count


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == '__main__':  # Bắt buộc có dòng này cho Multiprocessing trên Windows
    DATA_PATH = os.path.join('Data')
    DATASET_PATH = os.path.join('Dataset')
    LOG_PATH = os.path.join('Logs')
    os.makedirs(DATA_PATH, exist_ok=True)
    os.makedirs(LOG_PATH, exist_ok=True)

    label_file = os.path.join(DATASET_PATH, 'Text', 'label.csv')
    video_folder = os.path.join(DATASET_PATH, 'Videos')

    if not os.path.exists(label_file):
        print(f"Lỗi: Không tìm thấy {label_file}.")
        exit()

    df = pd.read_csv(label_file)
    if df.empty:
        print("File label.csv rỗng!")
        exit()

    selected_actions = sorted(df['LABEL'].unique())
    label_map = {action: idx for idx, action in enumerate(selected_actions)}

    with open(os.path.join(LOG_PATH, 'label_map.json'), 'w', encoding='utf-8') as f:
        json.dump(label_map, f, ensure_ascii=False, indent=4)

    print(f"\nSelected {len(selected_actions)} actions.")
    print(f"{datetime.now()} Start processing data (MULTIPROCESSING MODE)...")

    # Chuẩn bị dữ liệu để nạp vào các nhân CPU
    # Chuyển dataframe thành list các tuple để truyền vào hàm
    tasks = []
    for _, row in df.iterrows():
        tasks.append((row, label_map, DATA_PATH, video_folder))

    # --- CẤU HÌNH SỐ NHÂN CPU ---
    # Tự động lấy số nhân máy bạn (ví dụ máy 8 nhân sẽ chạy 8 video cùng lúc)
    num_workers = min(multiprocessing.cpu_count(), 12)  # Giới hạn tối đa 12 để không treo máy
    print(f"Running on {num_workers} CPU cores.")

    # Chạy song song
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Sử dụng tqdm để hiện thanh tiến trình
        results = list(tqdm(executor.map(process_single_video, tasks), total=len(tasks), desc="Processing"))

    print(f"{'-' * 50}\nDATA PROCESSING COMPLETED.")