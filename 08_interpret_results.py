# -*- coding: utf-8 -*-
"""
File 08: Diễn giải kết quả hồi quy (statsmodels)
- Tự động xử lý dữ liệu giống file 05 và 07
- Huấn luyện OLS trên tập train
- In summary và trích xuất các hệ số có ý nghĩa
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split

# =============================================================================
# 1. Đọc và chuẩn bị dữ liệu
# =============================================================================
file_path = r"D:\KTPTDL\salaries.csv"
df = pd.read_csv(file_path)
df = df.drop_duplicates()
print("Kích thước sau khi xóa trùng:", df.shape)

# Mã hóa experience_level và company_size
exp_map = {'EN': 0, 'MI': 1, 'SE': 2, 'EX': 3}
size_map = {'S': 0, 'M': 1, 'L': 2}
df['exp_enc'] = df['experience_level'].map(exp_map)
df['size_enc'] = df['company_size'].map(size_map)

# One-hot encoding cho job_title (top 20)
top_n = 20
top_jobs = df['job_title'].value_counts().head(top_n).index
df_dummies = pd.get_dummies(df['job_title'], prefix='job', drop_first=True)
cols_to_keep = [col for col in df_dummies.columns if any(job in col for job in top_jobs)]
df_dummies = df_dummies[cols_to_keep]
df = pd.concat([df, df_dummies], axis=1)

# Chọn features và target
numeric_features = ['work_year', 'remote_ratio', 'exp_enc', 'size_enc']
dummy_features = list(df_dummies.columns)
all_features = numeric_features + dummy_features
target = 'salary_in_usd'

X = df[all_features].copy()
y = df[target].copy()

# Chuyển bool -> int
bool_cols = X.select_dtypes(include=['bool']).columns
if len(bool_cols) > 0:
    X[bool_cols] = X[bool_cols].astype(int)

# Loại bỏ NaN nếu có
if X.isnull().any().any() or y.isnull().any():
    combined = pd.concat([X, y], axis=1).dropna()
    X = combined[all_features]
    y = combined[target]
    print("Đã loại bỏ NaN.")

print("Kích thước X:", X.shape)

# Kiểm tra kiểu dữ liệu
print("Kiểu dữ liệu X:")
print(X.dtypes.value_counts())

# =============================================================================
# 2. Chia train/test
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =============================================================================
# 3. Huấn luyện mô hình OLS
# =============================================================================
X_train_const = sm.add_constant(X_train)

# Đảm bảo tất cả đều là số (ép kiểu lần cuối)
X_train_const = X_train_const.apply(pd.to_numeric, errors='coerce')
# Loại bỏ dòng NaN nếu có (do ép kiểu)
if X_train_const.isnull().any().any():
    print("Có NaN sau khi ép kiểu, tiến hành loại bỏ...")
    X_train_const = X_train_const.dropna()
    y_train = y_train[X_train_const.index]

# Kiểm tra lại lần cuối
print("Kiểu dữ liệu X_train_const sau xử lý:")
print(X_train_const.dtypes.value_counts())

# Huấn luyện
model = sm.OLS(y_train, X_train_const).fit()

# =============================================================================
# 4. In kết quả
# =============================================================================
print("\n" + "="*60)
print("KẾT QUẢ HỒI QUY (statsmodels)")
print("="*60)
print(model.summary())

# =============================================================================
# 5. Trích xuất các hệ số có ý nghĩa (p-value < 0.05)
# =============================================================================
results_df = pd.DataFrame({
    'coef': model.params,
    'pvalue': model.pvalues
})
results_df = results_df[results_df['pvalue'] < 0.05].sort_values(by='coef', ascending=False)

print("\nCác biến có ý nghĩa thống kê (p < 0.05):")
print(results_df)

import matplotlib.pyplot as plt
import seaborn as sns

# Lấy Top 10 yếu tố ảnh hưởng mạnh nhất
top = results_df.head(10)

plt.figure(figsize=(10, 6))
# Vẽ biểu đồ thanh ngang
sns.barplot(x=top['coef'], y=top.index, hue=top.index, palette='viridis', legend=False)

plt.title("Top 10 Yếu tố Ảnh hưởng Mạnh nhất đến Lương", fontsize=14, pad=15)
plt.xlabel("Mức tăng/giảm lương ước tính (USD)", fontsize=12)
plt.ylabel("Yếu tố (Chức danh / Biến số)", fontsize=12)
plt.tight_layout()

# Lưu biểu đồ
plt.savefig('D:/KTPTDL/feature_importance.png', dpi=150)
plt.show()

print("Đã lưu biểu đồ Top Factors thành công!")