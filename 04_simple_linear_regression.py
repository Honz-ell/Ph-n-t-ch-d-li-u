# 04_simple_linear_regression.py
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

CLEANED_PATH = "D:/KTPTDL/salaries_cleaned.csv"
df = pd.read_csv(CLEANED_PATH)

# Biến độc lập: exp_enc, biến phụ thuộc: salary_in_usd
X = df['exp_enc']
y = df['salary_in_usd']

# Thêm hằng số
X = sm.add_constant(X)

# Xây dựng mô hình
model = sm.OLS(y, X).fit()
print(f"Hệ số xác định R-squared: {model.rsquared:.4f}")
print(model.summary())

# Vẽ scatter và đường hồi quy
plt.figure(figsize=(10,6))
sns.scatterplot(data=df, x='exp_enc', y='salary_in_usd', alpha=0.3)
# Vẽ đường hồi quy
X_line = sm.add_constant(pd.DataFrame({'exp_enc': [0,1,2,3]}))
y_line = model.predict(X_line)
plt.plot([0,1,2,3], ['Entry','Mid','Senior','Executive'], y_line, color='red', linewidth=2, label='Đường hồi quy')
plt.xlabel('Cấp bậc kinh nghiệm')
plt.ylabel('Lương (USD)')
plt.title('Hồi quy tuyến tính đơn: Lương theo kinh nghiệm')
plt.legend()
plt.savefig('D:/KTPTDL/simple_regression.png', dpi=150)
plt.show()