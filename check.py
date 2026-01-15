import mediapipe
import os

print("--- KIỂM TRA ĐƯỜNG DẪN THƯ VIỆN ---")
try:
    print(f"File mediapipe đang dùng nằm ở: {mediapipe.__file__}")
except Exception as e:
    print(f"Không tìm thấy đường dẫn file: {e}")

if "site-packages" in str(mediapipe.__file__):
    print("✅ Kết quả: Đang dùng thư viện cài đặt chuẩn.")
else:
    print("❌ Kết quả: Đang dùng nhầm file/thư mục cục bộ! Hãy xóa hoặc đổi tên nó.")