# ==========================================
# 1. TẮT CÁC WARNING KHÔNG CẦN THIẾT
# ==========================================
import os
import warnings

# Tắt log rác của TensorFlow (chỉ hiện lỗi Error)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# Tắt các warning của Python (DeprecationWarning, FutureWarning...)
warnings.filterwarnings('ignore')

import cv2
import numpy as np
import mediapipe as mp
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
from scipy.interpolate import interp1d
import random

# Đảm bảo file augment_function.py nằm cùng thư mục
#
from augment_function import inter_hand_distance, scale_keypoints_sequence, rotate_keypoints_sequence, \
    translate_keypoints_sequence, time_stretch_keypoints_sequence

mp_holistic = mp.solutions.holistic
N_UPPER_BODY_POSE_LANDMARKS = 25
N_HAND_LANDMARKS = 21
N_TOTAL_LANDMARKS = N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS + N_HAND_LANDMARKS

ALL_POSE_CONNECTIONS = list(mp_holistic.POSE_CONNECTIONS)
UPPER_BODY_POSE_CONNECTIONS = []
for connection in ALL_POSE_CONNECTIONS:
    if connection[0] < N_UPPER_BODY_POSE_LANDMARKS and connection[1] < N_UPPER_BODY_POSE_LANDMARKS:
        UPPER_BODY_POSE_CONNECTIONS.append(connection)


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
    # Kiểm tra dữ liệu đầu vào
    if not keypoints_sequence or len(keypoints_sequence) == 0:
        return None

    original_times = np.linspace(0, 1, len(keypoints_sequence))
    target_times = np.linspace(0, 1, target_len)

    num_features = keypoints_sequence[0].shape[0]
    interpolated_sequence = np.zeros((target_len, num_features))

    # === [FIX QUAN TRỌNG] ===
    # Nội suy 'cubic' yêu cầu ít nhất 4 điểm dữ liệu.
    # Nếu ít hơn (ví dụ video rất ngắn hoặc tay chỉ hiện 1-2 frame), ta dùng 'linear' để tránh lỗi.
    if len(keypoints_sequence) < 4:
        kind_interp = 'linear'  # Chuyển sang tuyến tính nếu ít frame
    else:
        kind_interp = 'cubic'  # Dùng cubic cho mượt nếu đủ frame

    for feature_idx in range(num_features):
        feature_values = [frame[feature_idx] for frame in keypoints_sequence]

        try:
            interpolator = interp1d(
                original_times, feature_values,
                kind=kind_interp,  # Sử dụng loại nội suy đã chọn ở trên
                bounds_error=False,
                fill_value="extrapolate"
            )
            interpolated_sequence[:, feature_idx] = interpolator(target_times)
        except Exception:
            # Nếu vẫn lỗi (ví dụ chỉ có 1 frame duy nhất), return None để bỏ qua mẫu này luôn
            return None

    return interpolated_sequence


def sequence_frames(video_path, holistic):
    sequence_frames_list = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Tránh lỗi chia cho 0 nếu video bị lỗi metadata (total_frames = 0)
    if total_frames > 0:
        step = max(1, total_frames // 100)
    else:
        step = 1

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step != 0:
            continue

        try:
            image, results = mediapipe_detection(frame, holistic)
            keypoints = extract_keypoints(results)
            if keypoints is not None:
                sequence_frames_list.append(keypoints)
        except Exception:
            continue

    cap.release()
    return sequence_frames_list


def create_action_folder(data_path, action):
    action_path = os.path.join(data_path, action)
    os.makedirs(action_path, exist_ok=True)
    return action_path


class GetTime():
    def __init__(self):
        self.starttime = datetime.now()

    def get_time(self):
        return datetime.now() - self.starttime


augmentations = [
    scale_keypoints_sequence,
    rotate_keypoints_sequence,
    translate_keypoints_sequence,
    time_stretch_keypoints_sequence,
    inter_hand_distance
]


def generate_augmented_samples(
        original_sequence,
        augmentation_functions,
        num_samples_to_generate: int,
        max_augs_per_sample: int = 3
):
    generated_samples = []
    if not original_sequence or not augmentation_functions:
        return generated_samples

    num_available_augs = len(augmentation_functions)

    for i in range(num_samples_to_generate):
        current_sequence = [kp.copy() if isinstance(kp, np.ndarray) else kp for kp in original_sequence]

        num_augs_to_apply = random.randint(1, min(max_augs_per_sample, num_available_augs))
        selected_aug_funcs_indices = random.sample(range(num_available_augs), num_augs_to_apply)
        selected_aug_funcs = [augmentation_functions[idx] for idx in selected_aug_funcs_indices]
        random.shuffle(selected_aug_funcs)

        for aug_func in selected_aug_funcs:
            current_sequence = aug_func(current_sequence)
            if not current_sequence or all(frame is None for frame in current_sequence):
                break

        if not current_sequence or all(frame is None for frame in current_sequence):
            continue

        generated_samples.append(current_sequence)

    return generated_samples


# ==========================================
# MAIN EXECUTION
# ==========================================

DATA_PATH = os.path.join('Data')
DATASET_PATH = os.path.join('Dataset')
LOG_PATH = os.path.join('Logs')
sequence_length = 60

os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(LOG_PATH, exist_ok=True)

label_file = os.path.join(DATASET_PATH, 'Text', 'label.csv')
video_folder = os.path.join(DATASET_PATH, 'Videos')

# Kiểm tra file label tồn tại không
if not os.path.exists(label_file):
    print(f"Error: Label file not found at {label_file}")
    # Tạo file mẫu nếu chưa có để tránh crash
    if not os.path.exists(os.path.dirname(label_file)):
        os.makedirs(os.path.dirname(label_file))
    with open(label_file, 'w', encoding='utf-8') as f:
        f.write("ID,VIDEO,LABEL\n")
    print("Created empty label.csv file.")

df = pd.read_csv(label_file)

if df.empty:
    print("Warning: label.csv is empty. No actions to process.")
    selected_actions = []
else:
    selected_actions = sorted(df['LABEL'].unique())

label_map = {action: idx for idx, action in enumerate(selected_actions)}

label_map_path = os.path.join(LOG_PATH, 'label_map.json')
with open(label_map_path, 'w', encoding='utf-8') as f:
    json.dump(label_map, f, ensure_ascii=False, indent=4)

print(f"\n Selected {len(selected_actions)} actions.")

time_tracker = GetTime()
print(f"{datetime.now()} Start processing data...")

if not df.empty:
    # Khởi tạo MediaPipe Holistic
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        action_position = {action: idx + 1 for idx, action in enumerate(pd.unique(df['LABEL']))}

        for _, row in tqdm(df.iterrows(), total=len(df), desc='Process actions'):
            action = row['LABEL']
            video_file = row['VIDEO']
            label = label_map[action]

            action_path = create_action_folder(DATA_PATH, action)

            # Đếm số file hiện có để đặt tên tiếp theo
            existing_files = [f for f in os.listdir(action_path) if f.endswith('.npz')]
            idx = len(existing_files)

            video_path = os.path.join(video_folder, video_file)

            if not os.path.exists(video_path):
                # print(f"Video not found: {video_path}")
                continue

            # 1. Trích xuất frames từ video
            frame_lists = sequence_frames(video_path, holistic)

            # ---> KIỂM TRA QUAN TRỌNG: Nếu video lỗi hoặc không có frame nào
            if not frame_lists or len(frame_lists) == 0:
                # print(f"  [Skip] Empty video or read error: {video_file}")
                continue

            # 2. Augmentation (Tăng cường dữ liệu)
            # ---> GIẢM SỐ LƯỢNG MẪU: Từ 1000 xuống 20 để chạy nhanh hơn
            NUM_AUGMENTATIONS = 20
            augmenteds = generate_augmented_samples(frame_lists, augmentations, NUM_AUGMENTATIONS, 5)

            # Thêm mẫu gốc vào danh sách
            augmenteds.append(frame_lists)

            # 3. Interpolate và Lưu file
            for aug in augmenteds:
                seq = interpolate_keypoints(aug)

                # ---> KIỂM TRA QUAN TRỌNG: Chỉ lưu nếu sequence hợp lệ
                if seq is not None:
                    file_path = os.path.join(action_path, f'{idx}.npz')
                    np.savez(
                        file_path,
                        sequence=seq,
                        label=label
                    )
                    idx += 1

print(f"{'-' * 50}\n")
print("DATA PROCESSING COMPLETED.")