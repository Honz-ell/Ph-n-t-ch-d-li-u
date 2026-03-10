# 03_hypothesis_testing.py
import pandas as pd
from scipy import stats

CLEANED_PATH = "D:/KTPTDL/salaries_cleaned.csv"
df = pd.read_csv(CLEANED_PATH)

print("--- KIỂM ĐỊNH GIẢ THUYẾT ---\n")

# 1. Kiểm định một mẫu: Lương trung bình của Data Engineer > 130,000 USD?
de_salary = df[df['job_title'] == 'Data Engineer']['salary_in_usd']
print(f"Số lượng Data Engineer: {len(de_salary)}")
t_stat, p_val = stats.ttest_1samp(de_salary, 130000, alternative='greater')
print(f"Kiểm định (DE > 130k): t = {t_stat:.4f}, p-value = {p_val:.6f}")
if p_val < 0.05:
    print("=> Bác bỏ H0: Lương trung bình DE lớn hơn 130k USD.\n")
else:
    print("=> Không đủ bằng chứng.\n")

# 2. Kiểm định hai mẫu: So sánh lương giữa Data Engineer và Data Analyst
da_salary = df[df['job_title'] == 'Data Analyst']['salary_in_usd']
print(f"Số lượng Data Analyst: {len(da_salary)}")
# Kiểm tra phương sai bằng nhau (Levene test)
levene_stat, levene_p = stats.levene(de_salary, da_salary)
print(f"Levene test p-value = {levene_p:.4f}")
equal_var = levene_p > 0.05
t_stat2, p_val2 = stats.ttest_ind(de_salary, da_salary, equal_var=equal_var)
print(f"Kiểm định DE vs DA: t = {t_stat2:.4f}, p-value = {p_val2:.6f}")
if p_val2 < 0.05:
    print("=> Có sự khác biệt có ý nghĩa thống kê giữa lương DE và DA.\n")
else:
    print("=> Không có sự khác biệt.\n")

# 3. So sánh lương giữa Remote và On-site
remote_salary = df[df['remote_type'] == 'Remote']['salary_in_usd']
onsite_salary = df[df['remote_type'] == 'On-site']['salary_in_usd']
print(f"Số lượng Remote: {len(remote_salary)}, On-site: {len(onsite_salary)}")
levene_stat3, levene_p3 = stats.levene(remote_salary, onsite_salary)
print(f"Levene test p-value = {levene_p3:.4f}")
equal_var3 = levene_p3 > 0.05
t_stat3, p_val3 = stats.ttest_ind(remote_salary, onsite_salary, equal_var=equal_var3)
print(f"Kiểm định Remote vs On-site: t = {t_stat3:.4f}, p-value = {p_val3:.6f}")
if p_val3 < 0.05:
    print("=> Có sự khác biệt có ý nghĩa giữa lương Remote và On-site.\n")
else:
    print("=> Không có sự khác biệt.\n")