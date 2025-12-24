import pandas as pd
import numpy as np
import os
import sys
import django

# 1. إعداد بيئة جانغو
try:
    sys.path.append(os.getcwd())
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'weather_predictor.settings')
    django.setup()
    from django.conf import settings
except Exception as e:
    print(f"❌ Error setting up Django environment: {e}")

def final_data_cleaner():
    print("--- Starting Final Data Cleaning (Regression Focused) ---")
    
    try:
        # 2. تعريف المسارات
        data_dir = os.path.join(settings.BASE_DIR, 'predictor', 'data')
        file1_path = os.path.join(data_dir, '17442_final_birlestirilmis.csv')
        file2_path = os.path.join(data_dir, 'merged_konak_pasaport.csv')
        output_path = os.path.join(data_dir, 'cleaned_weather_data.csv')

        if not os.path.exists(file1_path) or not os.path.exists(file2_path):
            raise FileNotFoundError(f"Source files not found in path: {data_dir}")

        # 3. تحميل البيانات وتجهيز التواريخ
        df1 = pd.read_csv(file1_path).dropna(subset=['yil', 'ay', 'gun', 'saat'])
        df2 = pd.read_csv(file2_path).dropna(subset=['YIL', 'AY', 'GUN', 'SAAT'])

        df1['date_time'] = pd.to_datetime(df1[['yil', 'ay', 'gun', 'saat']].rename(
            columns={'yil': 'year', 'ay': 'month', 'gun': 'day', 'saat': 'hour'}
        ))
        df2['date_time'] = pd.to_datetime(df2[['YIL', 'AY', 'GUN', 'SAAT']].rename(
            columns={'YIL': 'year', 'AY': 'month', 'GUN': 'day', 'SAAT': 'hour'}
        ))

        # 4. تعيين اتجاهات الرياح وتغيير أسماء الأعمدة
        wind_map = {'N': 0, 'NNE': 22.5, 'NE': 45, 'ENE': 67.5, 'E': 90, 'ESE': 112.5, 'SE': 135, 'SSE': 157.5,
                    'S': 180, 'SSW': 202.5, 'SW': 225, 'WSW': 247.5, 'W': 270, 'WNW': 292.5, 'NW': 315, 'NNW': 337.5}
        
        df1['wind_direction_deg'] = df1['ruzgarYon'].map(wind_map)
        df1 = df1.rename(columns={
            'sicaklik': 'temperature_c', 
            'nem': 'relative_humidity_pct',
            'ruzgarHiz': 'wind_speed_km_h', 
            'yagisMiktari': 'precipitation_total_mm',
            'radyasyon': 'shortwave_radiation_w_m2', 
            'guneslenmeSuresi': 'sunshine_duration_min',
            'basinc': 'pressure_hpa'
        })

        # 5. دمج البيانات ومعالجة القيم المفقودة
        merged_df = pd.merge(df1, df2[['date_time', 'basinc']], on='date_time', how='left')
        if 'basinc' in merged_df.columns:
            merged_df['pressure_hpa'] = merged_df['pressure_hpa'].fillna(merged_df['basinc'])

        merged_df = merged_df[merged_df['date_time'].dt.year >= 2020].copy()
        
        # حذف الأعمدة الوسيطة
        cols_to_drop = ['basinc', 'ruzgarYon', 'yil', 'ay', 'gun', 'saat']
        merged_df = merged_df.drop(columns=[c for c in cols_to_drop if c in merged_df.columns])

        # تنظيف الصفوف التي تفتقد بيانات أساسية
        critical_cols = ['temperature_c', 'pressure_hpa', 'relative_humidity_pct', 'wind_speed_km_h', 'wind_direction_deg']
        merged_df = merged_df.dropna(subset=critical_cols)

        # ملء بيانات المطر والتحجيم الزمني للإشعاع
        merged_df['precipitation_total_mm'] = merged_df['precipitation_total_mm'].fillna(0)
        merged_df['shortwave_radiation_w_m2'] = merged_df['shortwave_radiation_w_m2'].interpolate(method='linear').fillna(0)
        merged_df['sunshine_duration_min'] = merged_df['sunshine_duration_min'].interpolate(method='linear').fillna(0)

        # 6. إضافة مؤشر الـ UV (بدلاً من تصنيف الشمس أو المطر)
        merged_df['uv_index'] = (merged_df['shortwave_radiation_w_m2'] / 200.0).clip(0, 12)

        # 7. هندسة الميزات (Wind & Time)
        wd_rad = merged_df['wind_direction_deg'] * np.pi / 180
        merged_df['wind_direction_sin'] = np.sin(wd_rad)
        merged_df['wind_direction_cos'] = np.cos(wd_rad)
        merged_df['Wx'] = merged_df['wind_speed_km_h'] * merged_df['wind_direction_sin']
        merged_df['Wy'] = merged_df['wind_speed_km_h'] * merged_df['wind_direction_cos']

        merged_df['month_sin'] = np.sin(2 * np.pi * merged_df['date_time'].dt.month / 12)
        merged_df['month_cos'] = np.cos(2 * np.pi * merged_df['date_time'].dt.month / 12)
        merged_df['hour_sin'] = np.sin(2 * np.pi * merged_df['date_time'].dt.hour / 24)
        merged_df['hour_cos'] = np.cos(2 * np.pi * merged_df['date_time'].dt.hour / 24)

        # 8. ترتيب الأعمدة النهائي (تم حذف is_raining و is_sunny)
        ordered_columns = [
            'date_time', 'temperature_c', 'pressure_hpa', 'relative_humidity_pct', 
            'precipitation_total_mm', 'shortwave_radiation_w_m2', 'uv_index', 'sunshine_duration_min', 
            'wind_speed_km_h', 'wind_direction_deg', 'Wx', 'Wy', 
            'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 
            'wind_direction_sin', 'wind_direction_cos'
        ]
        
        final_df = merged_df[[col for col in ordered_columns if col in merged_df.columns]]
        final_df.to_csv(output_path, index=False)

        print(f"✅ Success! Regression-ready data saved at: {output_path}")
        print(f"📊 Total Features: {len(final_df.columns) - 1}") # ناقص عمود التاريخ

    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    final_data_cleaner()