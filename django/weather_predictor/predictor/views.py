from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from .utils import update_data_and_predict

# لاحظ: DRF يعفيك غالباً من @csrf_exempt لأنه مصمم للـ APIs
@api_view(['GET'])
def get_weather_forecast(request):
    try:
        # المنطق كما هو
        forecast_data = update_data_and_predict(hours_to_predict=24)
        
        # نستخدم Response الخاصة بـ DRF بدلاً من JsonResponse
        return Response({
            'status': 'success',
            'forecast': forecast_data
        }, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response({
            'status': 'error',
            'message': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)