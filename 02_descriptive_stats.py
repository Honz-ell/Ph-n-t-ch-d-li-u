# 02_descriptive_stats.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Đường dẫn file đã làm sạch
CLEANED_PATH = "D:/KTPTDL/salaries_cleaned.csv"

# Đọc dữ liệu
df = pd.read_csv(CLEANED_PATH)
print("Dữ liệu đã được nạp. Kích thước:", df.shape)

# 1. Thống kê mô tả cơ bản cho lương
print("\n--- Thống kê mô tả cho salary_in_usd ---")
print(df['salary_in_usd'].describe())

# 2. Vẽ histogram phân bố lương
plt.figure(figsize=(10, 6))
sns.histplot(df['salary_in_usd'], kde=True, bins=50)
plt.axvline(df['salary_in_usd'].mean(), color='r', linestyle='--', label='Mean')
plt.axvline(df['salary_in_usd'].median(), color='g', linestyle='--', label='Median')
plt.title('Phân bố mức lương (USD)')
plt.xlabel('Lương (USD)')
plt.ylabel('Tần suất')
plt.legend()
plt.savefig('D:/KTPTDL/histogram_salary.png', dpi=150)
plt.show()

# 3. Boxplot lương theo cấp bậc kinh nghiệm
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='experience_level', y='salary_in_usd', order=['EN','MI','SE','EX'])
plt.title('Lương theo cấp bậc kinh nghiệm')
plt.xlabel('Cấp bậc')
plt.ylabel('Lương (USD)')
plt.savefig('D:/KTPTDL/boxplot_exp.png', dpi=150)
plt.show()

# 4. Lương trung bình theo năm
plt.figure(figsize=(10, 6))
avg_by_year = df.groupby('work_year')['salary_in_usd'].mean().reset_index()
sns.lineplot(data=avg_by_year, x='work_year', y='salary_in_usd', marker='o')
plt.title('Lương trung bình theo năm')
plt.xlabel('Năm')
plt.ylabel('Lương trung bình (USD)')
plt.grid(True)
plt.savefig('D:/KTPTDL/line_by_year.png', dpi=150)
plt.show()

# 5. Top 10 chức danh phổ biến
top_jobs = df['job_title'].value_counts().head(10)
plt.figure(figsize=(12, 6))
sns.barplot(x=top_jobs.values, y=top_jobs.index)
plt.title('Top 10 chức danh phổ biến nhất')
plt.xlabel('Số lượng')
plt.ylabel('Chức danh')
plt.savefig('D:/KTPTDL/top_jobs.png', dpi=150)
plt.show()

print("\nĐã hoàn thành thống kê mô tả và lưu biểu đồ.")