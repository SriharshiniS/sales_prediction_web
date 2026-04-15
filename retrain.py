import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

data = pd.read_csv("new_sales_data.csv")

X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

model = LinearRegression()
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model retrained!")