import os
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
from django.conf import settings

def update_data_and_predict(hours_to_predict=24):
    print("--- Starting update_data_and_predict (Fixed Architecture) ---")
    
    try:
        # 1. إعداد المسارات
        csv_path = os.path.join(settings.BASE_DIR, 'predictor', 'data', 'cleaned_weather_data.csv')
        model_path = os.path.join(settings.BASE_DIR, 'predictor', 'ml', 'weather_regressor.pkl')
        
        if not os.path.exists(csv_path): raise FileNotFoundError(f"CSV not found at {csv_path}")
        if not os.path.exists(model_path): raise FileNotFoundError(f"Model not found at {model_path}")

        # تحميل البيانات والنموذج
        df = pd.read_csv(csv_path)
        df['date_time'] = pd.to_datetime(df['date_time'])
        model = joblib.load(model_path)

        # 2. حساب الفجوة الزمنية
        last_recorded_date = df.iloc[-1]['date_time']
        if last_recorded_date.tzinfo is not None:
            last_recorded_date = last_recorded_date.replace(tzinfo=None)
            
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        gap_hours = int((now - last_recorded_date).total_seconds() / 3600)
        
        if gap_hours < 0: gap_hours = 0
        
        total_steps = gap_hours + hours_to_predict
        current_history = df.copy()
        rows_to_save_to_csv = []
        api_response = []
        
        # ملاحظة هامة: الفجوة لديك كبيرة جداً (8538 ساعة)
        print(f"📊 Sync Status: Gap is {gap_hours}h, forecasting {hours_to_predict}h. Total: {total_steps} steps.")

        # 3. حلقة التنبؤ المتسلسل
        for i in range(1, total_steps + 1):
            next_date = last_recorded_date + timedelta(hours=i)
            
            # ميزات الوقت
            m, h, y = next_date.month, next_date.hour, next_date.year
            m_sin, m_cos = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
            h_sin, h_cos = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
            
            # استخراج ميزات الـ Lags
            last_row = current_history.iloc[-1]
            lag24_row = current_history.iloc[-24] if len(current_history) >= 24 else last_row
            
            # بناء المدخلات (يجب أن يطابق ترتيب features في train_model.py)
            features_dict = {
                'hour_sin': h_sin, 'hour_cos': h_cos,
                'month_sin': m_sin, 'month_cos': m_cos,
                'year': y,
                'wind_direction_sin': last_row.get('wind_direction_sin', 0),
                'wind_direction_cos': last_row.get('wind_direction_cos', 1),
                'temperature_c_lag_1': last_row['temperature_c'],
                'temperature_c_lag_24': lag24_row['temperature_c'],
                'pressure_hpa_lag_1': last_row['pressure_hpa'],
                'pressure_hpa_lag_24': lag24_row['pressure_hpa'],
                'relative_humidity_pct_lag_1': last_row['relative_humidity_pct'],
                'relative_humidity_pct_lag_24': lag24_row['relative_humidity_pct'],
                'Wx_lag_1': last_row['Wx'], 'Wx_lag_24': lag24_row['Wx'],
                'Wy_lag_1': last_row['Wy'], 'Wy_lag_24': lag24_row['Wy'],
                'uv_index_lag_1': last_row['uv_index'],
                'uv_index_lag_24': lag24_row['uv_index'],
                'precipitation_total_mm_lag_1': last_row['precipitation_total_mm'],
                'precipitation_total_mm_lag_24': lag24_row['precipitation_total_mm']
            }
            
            f_order = [
                'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'year',
                'wind_direction_sin', 'wind_direction_cos',
                'temperature_c_lag_1', 'temperature_c_lag_24',
                'pressure_hpa_lag_1', 'pressure_hpa_lag_24',
                'relative_humidity_pct_lag_1', 'relative_humidity_pct_lag_24',
                'Wx_lag_1', 'Wx_lag_24', 'Wy_lag_1', 'Wy_lag_24',
                'uv_index_lag_1', 'uv_index_lag_24',
                'precipitation_total_mm_lag_1', 'precipitation_total_mm_lag_24'
            ]
            
            input_df = pd.DataFrame([features_dict])[f_order]
            prediction = model.predict(input_df)[0]
            
            # فك حزمة المخرجات
            p_temp  = float(prediction[0])
            p_press = float(prediction[1])
            p_humid = float(np.clip(prediction[2], 0, 100))
            p_prec  = float(max(0, prediction[3]))
            p_rad   = float(max(0, prediction[4]))
            p_uv    = float(max(0, prediction[5]))
            p_wx    = float(prediction[6])
            p_wy    = float(prediction[7])
            
            speed = np.sqrt(p_wx**2 + p_wy**2)
            
            # حل الـ KeyError: إضافة sunshine_duration_min كقيمة تقديرية (أو 0)
            # بما أننا لا نتنبأ بها، سنضعها 0 لتتوافق مع هيكل الـ CSV
            p_sun = 60.0 if p_rad > 120 else 0.0

            # تجهيز الصف الجديد (يجب أن يحتوي على جميع أعمدة الـ CSV الأصلي)
            new_row = {
                'date_time': next_date,
                'temperature_c': p_temp,
                'pressure_hpa': p_press,
                'relative_humidity_pct': p_humid,
                'precipitation_total_mm': p_prec,
                'shortwave_radiation_w_m2': p_rad,
                'uv_index': p_uv,
                'sunshine_duration_min': p_sun, # العمود الذي كان مفقوداً
                'Wx': p_wx, 'Wy': p_wy,
                'wind_speed_km_h': float(speed),
                'wind_direction_deg': (np.degrees(np.arctan2(p_wx, p_wy)) + 360) % 360,
                'month_sin': m_sin, 'month_cos': m_cos, 'hour_sin': h_sin, 'hour_cos': h_cos,
                'wind_direction_sin': float(p_wx/speed) if speed > 0.1 else 0,
                'wind_direction_cos': float(p_wy/speed) if speed > 0.1 else 1
            }
            
            current_history = pd.concat([current_history, pd.DataFrame([new_row])], ignore_index=True)
            
            if next_date <= now:
                rows_to_save_to_csv.append(new_row)
            else:
                api_response.append({
                    'date_time': next_date.isoformat(),
                    'temperature_c': round(p_temp, 2),
                    'pressure_hpa': round(p_press, 2),
                    'relative_humidity_pct': round(p_humid, 1),
                    'uv_index': round(p_uv, 1),
                    'precipitation_mm': round(p_prec, 3),
                    'wind_speed_km_h': round(speed, 1)
                })

        # 4. حفظ البيانات المفقودة (التاريخية)
        if rows_to_save_to_csv:
            original_columns = df.columns.tolist()
            # التأكد من ترتيب الأعمدة تماماً كما في الملف الأصلي قبل الحفظ
            save_df = pd.DataFrame(rows_to_save_to_csv)[original_columns]
            save_df.to_csv(csv_path, mode='a', header=False, index=False)
            print(f"✅ CSV updated with {len(rows_to_save_to_csv)} rows.")

        return api_response

    except Exception as e:
        import traceback
        print(traceback.format_exc())
        raise e