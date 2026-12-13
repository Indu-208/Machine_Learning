import numpy as np
from statsmodels.tsa.arima.model import ARIMA
sales = [
    100, 120, 130, 125, 140, 150,
    160, 155, 170, 180, 190, 200,
    210, 205, 220, 230, 240, 250
]
model = ARIMA(sales, order=(2, 1, 1))
fitted_model = model.fit()
forecast = fitted_model.forecast(steps=5)
print("Next 5 Sales Predictions:")
for i, value in enumerate(forecast, start=1):
    print("Period", i, ":", round(value, 2))
