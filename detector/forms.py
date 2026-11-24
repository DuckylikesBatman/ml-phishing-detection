from django import forms


class URLForm(forms.Form):
    url = forms.CharField(
        label="URL to check",
        max_length=2048,
        widget=forms.TextInput(attrs={
            "placeholder": "https://example.com/login",
            "autofocus": True,
            "autocomplete": "off",
        }),
    )

    def clean_url(self):
        value = self.cleaned_data["url"].strip()
        if "://" not in value:
            value = "http://" + value
        return value
