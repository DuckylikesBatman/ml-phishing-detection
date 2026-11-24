from django.urls import path

from . import views

app_name = "detector"

urlpatterns = [
    path("", views.check_url, name="index"),
]
