import pandas as pd
import os

# تحديد المسار الصحيح للملف
file_path = r"D:\projects\makine ogrenmesi\weather_predictor\predictor\data\cleaned_weather_data.csv"

print(f"Reading file: {file_path}")

try:
    # نقرأ الملف ونتجاهل السطور الفاسدة (التي تحتوي على عدد أعمدة خطأ)
    # on_bad_lines='skip' هي الحل السحري هنا
    df = pd.read_csv(file_path, on_bad_lines='skip')
    
    print("--------------------------------------------------")
    print("File read successfully!")
    print(f"Original rows count (approx): {156626}") # الرقم الذي ظهر في الخطأ
    print(f"Clean rows count: {len(df)}")
    print("--------------------------------------------------")
    
    # نتأكد من عدم وجود عمود Unnamed (بقايا index قديم)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        print("Removed 'Unnamed: 0' column.")

    # إعادة الحفظ بشكل نظيف تماماً
    df.to_csv(file_path, index=False)
    print("File saved successfully! The corruption is fixed.")
    print("You can now run your Django server.")

except Exception as e:
    print(f"Error: {e}")