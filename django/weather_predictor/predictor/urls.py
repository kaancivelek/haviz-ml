# predictor/urls.py
from django.urls import path
from . import views

urlpatterns = [
    path('api/forecast/', views.get_weather_forecast, name='weather_forecast'),
]