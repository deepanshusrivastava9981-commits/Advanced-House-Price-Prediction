import pandas as pd
import numpy as np

np.random.seed(42)

n = 5000

data = pd.DataFrame({
    "area_sqft": np.random.randint(500, 4000, n),
    "bedrooms": np.random.randint(1, 7, n),
    "bathrooms": np.random.randint(1, 5, n),
    "age_years": np.random.randint(0, 30, n),
    "parking": np.random.randint(0, 4, n),
    "location": np.random.choice(
        ["Gomti Nagar", "Hazratganj", "Indira Nagar",
         "Aliganj", "Jankipuram", "Alambagh"],
        n
    )
})

location_prices = {
    "Gomti Nagar": 3500,
    "Hazratganj": 4500,
    "Indira Nagar": 3000,
    "Aliganj": 3200,
    "Jankipuram": 2400,
    "Alambagh": 2600
}

data["price"] = (
    data["area_sqft"] * data["location"].map(location_prices)
    + data["bedrooms"] * 150000
    + data["bathrooms"] * 100000
    + data["parking"] * 75000
    - data["age_years"] * 12000
    + np.random.normal(0, 150000, n)
)

data["price"] = data["price"].clip(lower=500000).round(0)

data.to_csv("house_data.csv", index=False)

print("Dataset generated successfully!")
print("Total Records:", len(data))
print(data.head())
print("\nDataset saved as house_data.csv")