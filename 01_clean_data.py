# 01_clean_data.py
import pandas as pd
import numpy as np

# Đường dẫn file dữ liệu (thay đổi nếu cần)
DATA_PATH = "D:/KTPTDL/salaries.csv"
CLEANED_PATH = "D:/KTPTDL/salaries_cleaned.csv"

# 1. Đọc dữ liệu
print("Đang đọc dữ liệu...")
df = pd.read_csv(DATA_PATH)
print(f"Kích thước ban đầu: {df.shape}")

# 2. Xóa các dòng trùng lặp
df = df.drop_duplicates()
print(f"Sau khi xóa trùng: {df.shape}")

# 3. Kiểm tra giá trị thiếu
print("\nGiá trị thiếu trong từng cột:")
print(df.isnull().sum())

# 4. Mã hóa các biến phân loại
#    experience_level (thứ tự)
exp_map = {'EN': 0, 'MI': 1, 'SE': 2, 'EX': 3}
df['exp_enc'] = df['experience_level'].map(exp_map)

#    company_size (thứ tự)
size_map = {'S': 0, 'M': 1, 'L': 2}
df['size_enc'] = df['company_size'].map(size_map)

#    remote_ratio -> tạo biến phân loại (để dùng sau)
df['remote_type'] = df['remote_ratio'].apply(lambda x: 'On-site' if x==0 else ('Hybrid' if x==50 else 'Remote'))

# 5. Lưu lại file đã làm sạch
df.to_csv(CLEANED_PATH, index=False)
print(f"\nĐã lưu dữ liệu sạch vào: {CLEANED_PATH}")