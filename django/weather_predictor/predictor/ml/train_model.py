import os
import sys
import django
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. إعداد بيئة جانغو
sys.path.append(os.getcwd())
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'weather_predictor.settings')
django.setup()
from django.conf import settings

# 2. تحميل البيانات
input_file_path = os.path.join(settings.BASE_DIR, 'predictor', 'data', 'cleaned_weather_data.csv')
print(f"📂 Loading data from: {input_file_path}")
df = pd.read_csv(input_file_path)
df['date_time'] = pd.to_datetime(df['date_time'])
df['year'] = df['date_time'].dt.year

# 3. هندسة الميزات (Lags & Rolling)
# أضفنا المطر هنا لإنشاء الـ Lags اللازمة للتدريب
lag_cols = [
    'temperature_c', 'pressure_hpa', 'relative_humidity_pct', 
    'precipitation_total_mm', 'Wx', 'Wy', 'uv_index'
]

print("⚙️ Calculating time-series features (Lags & Rolling)...")
for col in lag_cols:
    if col in df.columns:
        df[f'{col}_lag_1'] = df[col].shift(1)
        df[f'{col}_lag_24'] = df[col].shift(24)

# إضافة ميزات المتوسط المتحرك لضمان استقرار التنبؤ الطويل
rolling_cols = ['temperature_c', 'pressure_hpa', 'uv_index']
for col in rolling_cols:
    df[f'{col}_rolling_6h'] = df[col].rolling(6).mean()
    df[f'{col}_rolling_24h'] = df[col].rolling(24).mean()

df.dropna(inplace=True)

# 4. تحديد الميزات والأهداف (8 أهداف رقمية الآن)
features = [
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'year',
    'wind_direction_sin', 'wind_direction_cos',
    'temperature_c_lag_1', 'temperature_c_lag_24',
    'pressure_hpa_lag_1', 'pressure_hpa_lag_24',
    'relative_humidity_pct_lag_1', 'relative_humidity_pct_lag_24',
    'Wx_lag_1', 'Wx_lag_24', 'Wy_lag_1', 'Wy_lag_24',
    'uv_index_lag_1', 'uv_index_lag_24',
    'precipitation_total_mm_lag_1', 'precipitation_total_mm_lag_24'
]

reg_targets = [
    'temperature_c', 'pressure_hpa', 'relative_humidity_pct', 
    'precipitation_total_mm', 'shortwave_radiation_w_m2', 
    'uv_index', 'Wx', 'Wy'
]

X = df[features]
y = df[reg_targets]

# تقسيم البيانات (80% تدريب - 20% اختبار)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

tscv = TimeSeriesSplit(n_splits=3)

# 5. البحث عن أفضل معاملات (Grid Search)
print("\n🔍 Phase 1: Tuning Regressor Hyperparameters...")

base_model = xgb.XGBRegressor(n_jobs=-1, random_state=42, tree_method='hist')
multi_regressor = MultiOutputRegressor(base_model)

param_grid = {
    'estimator__n_estimators': [500, 1000],
    'estimator__learning_rate': [0.01, 0.05],
    'estimator__max_depth': [6, 8]
}

grid_search = GridSearchCV(
    multi_regressor, 
    param_grid, 
    cv=tscv, 
    scoring='neg_mean_absolute_error', 
    verbose=1
)

grid_search.fit(X_train, y_train)

print("-" * 50)
print(f"✅ BEST PARAMETERS: {grid_search.best_params_}")
print("-" * 50)

# 6. التقييم الشامل لجميع الأهداف (الـ Matrix الكاملة)
print("\n" + "="*120)
print(f"{'FINAL PERFORMANCE MATRIX (ALL 8 TARGETS)':^120}")
print("="*120)
print(f"{'Target Variable':<25} | {'MAE':<15} | {'RMSE':<15} | {'R2 Score':<15}")
print("-" * 120)

test_preds = grid_search.best_estimator_.predict(X_test)

for i, target in enumerate(reg_targets):
    y_true = y_test[target]
    y_pred = test_preds[:, i]
    
    # تصحيح أي قيم سالبة قد تظهر في المطر أو الـ UV بسبب طبيعة الـ Regression
    if target in ['precipitation_total_mm', 'uv_index', 'shortwave_radiation_w_m2']:
        y_pred = np.maximum(y_pred, 0)
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    print(f"{target:<25} | {mae:<15.4f} | {rmse:<15.4f} | {r2:<15.4f}")

# 7. إعادة التدريب النهائي على 100% من البيانات لضمان الجاهزية للإنتاج
print("\n" + "="*120)
print(f"{'FINAL PHASE: RE-TRAINING ON 100% DATASET':^120}")
print("="*120)
final_model = grid_search.best_estimator_.fit(X, y)

# 8. الحفظ
model_path = os.path.join(settings.BASE_DIR, 'predictor', 'ml', 'weather_regressor.pkl')
os.makedirs(os.path.dirname(model_path), exist_ok=True)
joblib.dump(final_model, model_path)

print(f"\n🚀 SUCCESS: Recursive-Ready Regressor saved at: {model_path}")