# -*- coding: utf-8 -*-
"""
File 07: Đánh giá mô hình trên tập test và vẽ biểu đồ phần dư
- Load dữ liệu, xử lý giống như file 05
- Sử dụng mô hình LinearRegression từ sklearn
- Tính toán MSE, RMSE, R-squared trên tập test
- Vẽ biểu đồ phần dư và lưu lại
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# =============================================================================
# 1. Đọc và chuẩn bị dữ liệu (giống file 05)
# =============================================================================
file_path = r"D:\KTPTDL\salaries.csv"
df = pd.read_csv(file_path)
df = df.drop_duplicates()

# Mã hóa experience_level và company_size
exp_map = {'EN':0, 'MI':1, 'SE':2, 'EX':3}
size_map = {'S':0, 'M':1, 'L':2}
df['exp_enc'] = df['experience_level'].map(exp_map)
df['size_enc'] = df['company_size'].map(size_map)

# One-hot encoding cho job_title (top 20)
top_n = 20
top_jobs = df['job_title'].value_counts().head(top_n).index
df_dummies = pd.get_dummies(df['job_title'], prefix='job', drop_first=True)
cols_to_keep = [col for col in df_dummies.columns if any(job in col for job in top_jobs)]
df_dummies = df_dummies[cols_to_keep]
df = pd.concat([df, df_dummies], axis=1)

# Chọn features
numeric_features = ['work_year', 'remote_ratio', 'exp_enc', 'size_enc']
dummy_features = list(df_dummies.columns)
all_features = numeric_features + dummy_features
target = 'salary_in_usd'

X = df[all_features].copy()
y = df[target].copy()

# Chuyển bool sang int
bool_cols = X.select_dtypes(include=['bool']).columns
if len(bool_cols) > 0:
    X[bool_cols] = X[bool_cols].astype(int)

# Kiểm tra NaN, nếu có thì loại bỏ
if X.isnull().any().any() or y.isnull().any():
    combined = pd.concat([X, y], axis=1).dropna()
    X = combined[all_features]
    y = combined[target]

# =============================================================================
# 2. Chia train/test
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =============================================================================
# 3. Huấn luyện mô hình trên tập train
# =============================================================================
model = LinearRegression()
model.fit(X_train, y_train)

# =============================================================================
# 4. Dự báo trên tập test và đánh giá
# =============================================================================
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error (MAE): {mae:,.2f} USD")
print("--- ĐÁNH GIÁ TRÊN TẬP TEST ---")
print(f"MSE: {mse:,.0f}")
print(f"RMSE: {rmse:,.0f} USD")
print(f"R-squared: {r2:.4f}")

# =============================================================================
# 5. Tính phần dư và vẽ biểu đồ
# =============================================================================
residuals = y_test - y_pred

# Lưu residuals vào file CSV để sau này dùng nếu cần
residuals_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred, 'Residuals': residuals})
residuals_df.to_csv(r'D:\KTPTDL\residuals.csv', index=False)
print("Đã lưu residuals.csv")

# Vẽ biểu đồ phân tán residuals vs predicted
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.scatter(y_pred, residuals, alpha=0.3)
plt.axhline(y=0, color='red', linestyle='--',linewidth=2)
plt.xlabel('Giá trị dự đoán (Predicted)')
plt.ylabel('Phần dư (Residuals)')
plt.title('Residual Plot')

# Vẽ histogram của phần dư
plt.subplot(1,2,2)
sns.histplot(residuals, kde=True, bins=30)
plt.xlabel('Phần dư')
plt.title('Histogram của phần dư')

plt.tight_layout()
plt.savefig(r'D:\KTPTDL\residual_analysis.png')
plt.show()

print("Đã lưu residual_analysis.png")