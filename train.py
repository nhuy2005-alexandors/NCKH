import os
import glob
import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Bidirectional
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# --- 1. CẤU HÌNH ---
DATA_PATH = 'Data'
LABEL_MAP_PATH = os.path.join('Logs', 'label_map.json')
CHECKPOINT_DIR = os.path.join('Models', 'checkpoints')
FINAL_MODEL_PATH = os.path.join('Models', 'action.h5')  # Lưu thẳng file .h5
BATCH_SIZE = 32
EPOCHS = 100
AUTOTUNE = tf.data.AUTOTUNE

# Tạo thư mục lưu nếu chưa có
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs('Models', exist_ok=True)

# --- 2. LOAD DỮ LIỆU ---
print("Đang load danh sách file...")
if not os.path.exists(LABEL_MAP_PATH):
    print(f"Lỗi: Không tìm thấy file {LABEL_MAP_PATH}")
    exit()

with open(LABEL_MAP_PATH, 'r', encoding='utf-8') as f:
    label_map = json.load(f)
NUM_CLASSES = len(label_map)
print(f"Số lượng hành động cần học: {NUM_CLASSES}")

# Tìm tất cả file .npz
file_pattern = os.path.join(DATA_PATH, '**', '*.npz')
all_files = glob.glob(file_pattern, recursive=True)

if len(all_files) == 0:
    print("Lỗi: Không tìm thấy dữ liệu .npz nào!")
    exit()

# Lấy nhãn từ tên thư mục cha
labels = [os.path.basename(os.path.dirname(p)) for p in all_files]

# Chia tập Train/Val/Test
try:
    train_files, temp_files = train_test_split(all_files, test_size=0.2, random_state=42, stratify=labels)
    val_files, test_files = train_test_split(temp_files, test_size=0.5, random_state=42, stratify=None)
except:
    print("Cảnh báo: Dữ liệu ít, chia ngẫu nhiên (không Stratify)...")
    train_files, temp_files = train_test_split(all_files, test_size=0.2, random_state=42)
    val_files, test_files = train_test_split(temp_files, test_size=0.5, random_state=42)

print(f"Train: {len(train_files)} mẫu | Val: {len(val_files)} mẫu | Test: {len(test_files)} mẫu")


# --- 3. DATA PIPELINE (Tối ưu tốc độ đọc) ---
def load_npz(path):
    path = path.decode('utf-8')
    try:
        data = np.load(path)
        seq = data['sequence'].astype(np.float32)
        lbl = int(data['label'])
        return seq, lbl
    except:
        return np.zeros((60, 201), dtype=np.float32), -1


def tf_parse_function(path):
    seq, lbl = tf.numpy_function(load_npz, [path], [tf.float32, tf.int32])
    seq.set_shape((60, 201))  # Input shape cố định
    lbl.set_shape([])
    return seq, lbl


def create_dataset(files, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices(files)
    if shuffle:
        ds = ds.shuffle(len(files))
    ds = ds.map(tf_parse_function, num_parallel_calls=AUTOTUNE)
    ds = ds.filter(lambda x, y: y >= 0)  # Lọc file lỗi
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


train_ds = create_dataset(train_files, shuffle=True)
val_ds = create_dataset(val_files)
test_ds = create_dataset(test_files)

# --- 4. MODEL LSTM ---
model = tf.keras.models.Sequential([
    tf.keras.Input(shape=(60, 201)),

    Bidirectional(LSTM(128, return_sequences=True)),
    BatchNormalization(), Dropout(0.3),

    Bidirectional(LSTM(128, return_sequences=True)),
    BatchNormalization(), Dropout(0.3),

    Bidirectional(LSTM(64)),  # Layer cuối của LSTM không return sequence
    BatchNormalization(), Dropout(0.3),

    Dense(128, activation='relu'),
    BatchNormalization(), Dropout(0.3),

    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# --- 5. TRAINING ---
# Lưu file .h5 để tránh lỗi TensorFlow 2.13
checkpoint_path = os.path.join(CHECKPOINT_DIR, 'best_model.h5')

callbacks = [
    ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
]

print("\n--- BẮT ĐẦU TRAINING TRÊN TERMINAL ---")
history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds,
    callbacks=callbacks
)

# --- 6. LƯU KẾT QUẢ ---
print("\n--- Đang lưu model cuối cùng... ---")
model.save(FINAL_MODEL_PATH)
print(f"XONG! Model đã được lưu tại: {FINAL_MODEL_PATH}")