import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr

# ===== Исходные данные =====
X, y = [50, 60, 70], [200, 240, 280]
corr = pearsonr(X, y)[0]
model = sm.OLS(y, sm.add_constant(X)).fit()

print("ИСХОДНЫЕ ДАННЫЕ")
print(f"  Корреляция: {corr}")
# Для numpy array используем прямую индексацию
print(f"  Уравнение: Sales = {model.params[0]:.0f} + {model.params[1]:.0f} * Реклама")
print(f"  R² = {model.rsquared}")

# ===== CSV данные =====
df = pd.read_csv('advertising.csv')
print("\nДАННЫЕ ИЗ CSV")

for channel in ['TV', 'Radio', 'Newspaper']:
    corr = pearsonr(df[channel], df['Sales'])[0]
    model = sm.OLS(df['Sales'], sm.add_constant(df[channel])).fit()
    
    print(f"\n{channel}:")
    print(f"  Корреляция = {corr:.3f}")
    # Для DataFrame используем .iloc[]
    print(f"  Уравнение: Sales = {model.params.iloc[0]:.2f} + {model.params.iloc[1]:.4f} * {channel}")
    print(f"  R² = {model.rsquared:.3f}")