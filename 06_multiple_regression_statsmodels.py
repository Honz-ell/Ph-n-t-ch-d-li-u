# -*- coding: utf-8 -*-
"""
Multiple Linear Regression with statsmodels
- Xử lý lỗi object bằng cách ép kiểu bool -> int
- Kiểm tra và loại bỏ NaN
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split

# =============================================================================
# 1. Đọc dữ liệu
# =============================================================================
# THAY ĐƯỜNG DẪN CỦA BẠN VÀO ĐÂY
file_path = r"D:\KTPTDL\salaries.csv"
df = pd.read_csv(file_path)
print("Kích thước dữ liệu gốc:", df.shape)

# Xóa dòng trùng lặp
df = df.drop_duplicates()
print("Sau khi xóa trùng:", df.shape)

# =============================================================================
# 2. Tạo các biến số cho mô hình
# =============================================================================
# Mã hóa experience_level
exp_map = {'EN': 0, 'MI': 1, 'SE': 2, 'EX': 3}
df['exp_enc'] = df['experience_level'].map(exp_map)

# Mã hóa company_size
size_map = {'S': 0, 'M': 1, 'L': 2}
df['size_enc'] = df['company_size'].map(size_map)

# =============================================================================
# 3. Xử lý job_title bằng One-Hot Encoding
# =============================================================================
top_n = 20
top_jobs = df['job_title'].value_counts().head(top_n).index

# Tạo dummy, drop_first để tránh đa cộng tuyến
df_dummies = pd.get_dummies(df['job_title'], prefix='job', drop_first=True)

# Chỉ giữ lại các cột dummy của top jobs
cols_to_keep = [col for col in df_dummies.columns if any(job in col for job in top_jobs)]
df_dummies = df_dummies[cols_to_keep]

# Ghép với dataframe gốc
df = pd.concat([df, df_dummies], axis=1)

# =============================================================================
# 4. Chọn features và target, xử lý kiểu dữ liệu
# =============================================================================
numeric_features = ['work_year', 'remote_ratio', 'exp_enc', 'size_enc']
dummy_features = list(df_dummies.columns)

all_features = numeric_features + dummy_features
target = 'salary_in_usd'

X = df[all_features].copy()
y = df[target].copy()

# ----- QUAN TRỌNG: Chuyển tất cả các cột bool thành int (0/1) -----
bool_cols = X.select_dtypes(include=['bool']).columns
if len(bool_cols) > 0:
    print(f"Chuyển {len(bool_cols)} cột bool sang int.")
    X[bool_cols] = X[bool_cols].astype(int)

# Kiểm tra kiểu dữ liệu sau khi chuyển
print("\nKiểu dữ liệu sau khi xử lý:")
print(X.dtypes.value_counts())

# Kiểm tra giá trị thiếu
if X.isnull().any().any() or y.isnull().any():
    print("Có giá trị thiếu! Tiến hành xử lý...")
    # Loại bỏ các dòng có NaN (có thể do map không thành công)
    combined = pd.concat([X, y], axis=1)
    combined = combined.dropna()
    X = combined[all_features]
    y = combined[target]
    print(f"Kích thước sau khi loại NaN: X {X.shape}, y {y.shape}")
else:
    print("Không có giá trị thiếu.")

# =============================================================================
# 5. Chia train/test
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nKích thước tập train: {X_train.shape}")
print(f"Kích thước tập test: {X_test.shape}")

# =============================================================================
# 6. Huấn luyện mô hình với statsmodels
# =============================================================================
X_train_const = sm.add_constant(X_train)

# Đảm bảo tất cả đều là số (lần cuối)
X_train_const = X_train_const.apply(pd.to_numeric, errors='coerce')
# Kiểm tra lại NaN (nếu có do ép kiểu)
if X_train_const.isnull().any().any():
    # Xóa các dòng có NaN
    X_train_const = X_train_const.dropna()
    y_train = y_train[X_train_const.index]  # đồng bộ index

# Huấn luyện
model = sm.OLS(y_train, X_train_const).fit()

print("\n" + "="*60)
print("KẾT QUẢ HỒI QUY (statsmodels)")
print("="*60)
print(model.summary())

# =============================================================================
# 7. Đánh giá trên tập test với sklearn
# =============================================================================
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

model_sk = LinearRegression()
model_sk.fit(X_train, y_train)

y_pred = model_sk.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2_test = r2_score(y_test, y_pred)

print("\nĐánh giá trên tập test (sklearn):")
print(f"  RMSE: {rmse:,.2f} USD")
print(f"  R-squared: {r2_test:.4f}")