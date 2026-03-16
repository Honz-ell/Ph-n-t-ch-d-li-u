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

# 4. Lương trung vị theo năm
plt.figure(figsize=(10, 6))
avg_by_year = df.groupby('work_year')['salary_in_usd'].median().reset_index()
sns.lineplot(data=avg_by_year, x='work_year', y='salary_in_usd', marker='o')
plt.title('Lương trung vị theo năm')
plt.xlabel('Năm')
plt.ylabel('Lương trung vị (USD)')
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
# 6. Biểu đồ Ma trận Tương quan (Correlation Heatmap)
cols_to_corr = ['salary_in_usd', 'exp_enc', 'size_enc']
corr_matrix = df[cols_to_corr].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, 
            annot=True, 
            cmap='coolwarm', 
            fmt=".2f", 
            vmin=-1, vmax=1, 
            linewidths=1, 
            annot_kws={"size": 12})
plt.title('Biểu đồ ma trận tương quan giữa LƯƠNG, KINH NGHIỆM và QUY MÔ CÔNG TY', fontsize=14, pad=15)
plt.tight_layout()
plt.savefig('D:/KTPTDL/correlation_heatmap.png', dpi=150)
plt.show()

print("\nĐã hoàn thành thống kê mô tả và lưu toàn bộ biểu đồ.")


# 7. Biểu đồ Boxplot: Lương theo Hình thức làm việc (Remote vs Onsite)
plt.figure(figsize=(9, 6))
# Lưu ý: Cột remote_ratio thường là 0 (Onsite), 50 (Hybrid), 100 (Remote)
sns.boxplot(data=df, x='remote_ratio', y='salary_in_usd', palette='Set2', legend=False)
plt.title('Phân bố Mức lương theo Hình thức làm việc', fontsize=14, pad=15)
plt.xlabel('Tỷ lệ làm việc từ xa (%)')
plt.ylabel('Lương (USD)')
plt.savefig('D:/KTPTDL/boxplot_remote.png', dpi=150)
plt.show()

# 8. Biểu đồ Phân phối Lương với Thang đo Logarit (Log Scale)
plt.figure(figsize=(10, 6))
sns.histplot(df['salary_in_usd'], kde=True, bins=50, color='purple')
plt.xscale("log") # BÍ QUYẾT Ở ĐÂY: Dùng thang đo Log để biểu đồ chuẩn hình chuông
plt.title('Phân bố Mức lương (Thang đo Logarit)', fontsize=14, pad=15)
plt.xlabel('Lương (USD - Thang đo Log)')
plt.ylabel('Tần suất')
plt.savefig('D:/KTPTDL/histogram_log_salary.png', dpi=150)
plt.show()

# 9. Biểu đồ Gộp (Grouped Boxplot): Kinh nghiệm + Quy mô công ty
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='experience_level', y='salary_in_usd', hue='company_size', 
            order=['EN','MI','SE','EX'], hue_order=['S', 'M', 'L'])
plt.title('Mức lương theo Cấp bậc kinh nghiệm và Quy mô công ty', fontsize=14, pad=15)
plt.xlabel('Cấp bậc kinh nghiệm')
plt.ylabel('Lương (USD)')
plt.legend(title='Quy mô Cty')
plt.savefig('D:/KTPTDL/boxplot_exp_size.png', dpi=150)
plt.show()