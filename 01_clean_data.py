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

# 3. Kiểm tra và Xử lý rác (Thiếu dữ liệu & Ngoại lai)
print("\nGiá trị thiếu trong từng cột:")
print(df.isnull().sum())

# Xóa các dòng bị thiếu dữ liệu (Missing values)
df = df.dropna()
# Lọc bỏ các giá trị ngoại lai (Outliers) - Chỉ lấy lương dưới 500.000 USD
df = df[df['salary_in_usd'] <= 500000]

# 4. Mã hóa các biến phân loại
#    experience_level (thứ tự)
exp_map = {'EN': 0, 'MI': 1, 'SE': 2, 'EX': 3}
df['exp_enc'] = df['experience_level'].map(exp_map)

#    company_size (thứ tự)
size_map = {'S': 0, 'M': 1, 'L': 2}
df['size_enc'] = df['company_size'].map(size_map)

#    remote_ratio -> tạo biến phân loại (để dùng sau)
df['remote_type'] = df['remote_ratio'].apply(lambda x: 'On-site' if x==0 else ('Hybrid' if x==50 else 'Remote'))

# 5. Reset index cho mượt mà trước khi lưu
df = df.reset_index(drop=True)

# 6. LƯU LẠI FILE (Bắt buộc phải nằm ở cuối cùng)
df.to_csv(CLEANED_PATH, index=False)
print(f"\nĐã lưu dữ liệu sạch vào: {CLEANED_PATH}")

# 7. In ra kiểm tra lần cuối để báo cáo
print("\n--- Dữ liệu sau khi làm sạch ---")
print(f"Số lượng bản ghi còn lại: {len(df)} dòng")
print(df['salary_in_usd'].describe())