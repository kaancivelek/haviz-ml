from django.core.management.base import BaseCommand
from predictor.ml.data_cleaner import clean_and_process_data


class Command(BaseCommand):
    help = "Clean and preprocess weather data"

    def handle(self, *args, **options):
        clean_and_process_data()
        self.stdout.write(self.style.SUCCESS("Weather data cleaned successfully."))
