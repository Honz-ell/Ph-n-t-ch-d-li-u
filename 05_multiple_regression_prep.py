# 05_multiple_regression_prep.py
import pandas as pd
from sklearn.model_selection import train_test_split

CLEANED_PATH = "D:/KTPTDL/salaries_cleaned.csv"
df = pd.read_csv(CLEANED_PATH)

# Chọn các cột cần thiết
features = ['work_year', 'experience_level', 'job_title', 'remote_ratio', 'company_size']
X = df[features]
y = df['salary_in_usd']

# Chia train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

# Mã hóa thứ tự
exp_map = {'EN': 0, 'MI': 1, 'SE': 2, 'EX': 3}
size_map = {'S': 0, 'M': 1, 'L': 2}

X_train['exp_enc'] = X_train['experience_level'].map(exp_map)
X_train['size_enc'] = X_train['company_size'].map(size_map)
X_test['exp_enc'] = X_test['experience_level'].map(exp_map)
X_test['size_enc'] = X_test['company_size'].map(size_map)

# One-hot encoding cho job_title (chỉ lấy top 20 để tránh quá nhiều cột)
top_n = 20
top_jobs = X_train['job_title'].value_counts().head(top_n).index

X_train = pd.get_dummies(X_train, columns=['job_title'], prefix='job')
X_test = pd.get_dummies(X_test, columns=['job_title'], prefix='job')

# Đảm bảo các cột giống nhau giữa train và test
for col in X_train.columns:
    if col not in X_test.columns and col.startswith('job_'):
        X_test[col] = 0

# Chọn các cột cuối cùng
final_features = ['work_year', 'remote_ratio', 'exp_enc', 'size_enc'] + [col for col in X_train.columns if col.startswith('job_')]

X_train_final = X_train[final_features]
X_test_final = X_test[final_features]

# Lưu lại
X_train_final.to_csv('D:/KTPTDL/X_train.csv', index=False)
X_test_final.to_csv('D:/KTPTDL/X_test.csv', index=False)
y_train.to_csv('D:/KTPTDL/y_train.csv', index=False)
y_test.to_csv('D:/KTPTDL/y_test.csv', index=False)

print("Đã lưu các file train/test.")