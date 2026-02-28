# BrightMart Retail - Synthetic Data Generation
# Student Project

import pandas as pd
import numpy as np
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata


# ------------------------------------------------
# 1. First we create a sample original dataset
# ------------------------------------------------

np.random.seed(10)  # so results stay same every time

customers = 500

data = {
    "Customer_ID": range(1, customers + 1),
    "Age": np.random.randint(18, 65, customers),
    "Gender": np.random.choice(["Male", "Female"], customers),
    "Region": np.random.choice(["North", "South", "East", "West"], customers),
    "Annual_Income": np.random.randint(20000, 100000, customers),
    "Purchase_Frequency": np.random.randint(1, 20, customers),
    "Average_Spend": np.random.randint(50, 500, customers),
    "Product_Category": np.random.choice(
        ["Electronics", "Clothing", "Groceries", "Home"], customers
    ),
    "Payment_Method": np.random.choice(["Card", "Cash", "Online"], customers)
}

df = pd.DataFrame(data)

# save original file
df.to_csv("brightmart_original_data.csv", index=False)

print("Original dataset created.")
print(df.head())


# ------------------------------------------------
# 2. Convert data into dictionary format
# ------------------------------------------------

data_dictionary = df.to_dict(orient="records")

print("\nData converted into dictionary format.")
print("Example record:")
print(data_dictionary[0])


# ------------------------------------------------
# 3. Prepare metadata for synthetic model
# ------------------------------------------------

metadata = SingleTableMetadata()
metadata.detect_from_dataframe(data=df)


# ------------------------------------------------
# 4. Train synthetic model
# ------------------------------------------------

model = GaussianCopulaSynthesizer(metadata)
model.fit(df)

print("\nModel training completed.")


# ------------------------------------------------
# 5. Generate synthetic data
# ------------------------------------------------

synthetic_df = model.sample(num_rows=500)

synthetic_df.to_csv("brightmart_synthetic_data.csv", index=False)

print("\nSynthetic dataset generated successfully.")
print(synthetic_df.head())