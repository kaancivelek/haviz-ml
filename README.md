# Haviz ML – Weather Forecasting System

A web application that performs weather forecasting using Django and machine learning techniques.

## Features

- API endpoints built with Django REST Framework
- Machine learning models using XGBoost and scikit-learn
- Weather data cleaning and preprocessing
- 24-hour weather forecasts

## Requirements

- Python 3.8+
- pip

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd haviz-ml
````

2. Create a virtual environment (recommended):

```bash
python -m venv venv
```

3. Activate the virtual environment:

* Windows:

```bash
venv\Scripts\activate
```

* Linux/Mac:

```bash
source venv/bin/activate
```

4. Install dependencies:

```bash
cd django
pip install -r requirements.txt
```

5. Run database migrations:

```bash
cd weather_predictor
python manage.py migrate
```

6. Start the development server:

```bash
python manage.py runserver
```

The application will be available at `http://127.0.0.1:8000/`.

## Project Structure

```
haviz-ml/
├── django/
│   ├── requirements.txt
│   └── weather_predictor/
│       ├── manage.py
│       ├── db.sqlite3
│       ├── predictor/
│       │   ├── ml/              # Machine learning models
│       │   ├── data/            # Dataset files
│       │   └── views.py         # API views
│       └── weather_predictor/
│           └── settings.py      # Django configuration
└── README.md
```

## API Usage

### Weather Forecast

```http
GET /api/weather-forecast/
```

Returns a 24-hour weather forecast.

## Technologies

* Django 5.2.9
* Django REST Framework
* scikit-learn
* XGBoost
* pandas
* numpy

## License

This project is private.

## Team

* **Naciye Kaya**
* **Louai Aldalati**
* **Kaan Civelek**

