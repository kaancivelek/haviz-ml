# Haviz ML - Hava Durumu Tahmin Sistemi

Django ve makine öğrenmesi kullanarak hava durumu tahmini yapan web uygulaması.

## Özellikler

- Django REST Framework ile API endpoint'leri
- XGBoost ve scikit-learn ile makine öğrenmesi modelleri
- Hava durumu verilerinin temizlenmesi ve işlenmesi
- 24 saatlik hava durumu tahminleri

## Gereksinimler

- Python 3.0+
- pip

## Kurulum

1. Projeyi klonlayın:
```bash
git clone <repository-url>
cd haviz-ml
```

2. Sanal ortam oluşturun (önerilir):
```bash
python -m venv venv
```

3. Sanal ortamı aktifleştirin:
   - Windows:
   ```bash
   venv\Scripts\activate
   ```
   - Linux/Mac:
   ```bash
   source venv/bin/activate
   ```

4. Bağımlılıkları yükleyin:
```bash
cd django
pip install -r requirements.txt
```

5. Veritabanı migrasyonlarını çalıştırın:
```bash
cd weather_predictor
python manage.py migrate
```

6. Sunucuyu başlatın:
```bash
python manage.py runserver
```

Uygulama `http://127.0.0.1:8000/` adresinde çalışacaktır.

## Proje Yapısı

```
haviz-ml/
├── django/
│   ├── requirements.txt
│   └── weather_predictor/
│       ├── manage.py
│       ├── db.sqlite3
│       ├── predictor/
│       │   ├── ml/              # Makine öğrenmesi modelleri
│       │   ├── data/            # Veri dosyaları
│       │   └── views.py         # API view'ları
│       └── weather_predictor/
│           └── settings.py      # Django ayarları
└── README.md
```

## API Kullanımı

### Hava Durumu Tahmini

```bash
GET /api/weather-forecast/
```

24 saatlik hava durumu tahmini döner.

## Teknolojiler

- Django 5.2.9
- Django REST Framework
- scikit-learn
- XGBoost
- pandas
- numpy

## Lisans

Bu proje özel bir projedir.

## Ekip
Naciye Kaya
Louai Aldalati
Kaan Civelek