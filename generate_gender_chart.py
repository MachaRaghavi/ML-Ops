import pandas as pd
import matplotlib.pyplot as plt
import mlflow

df = pd.read_csv("data/retail_sales.csv")

# Group by Product Category and Gender, sum Total Amount
grouped = df.groupby(["Product Category", "Gender"])["Total Amount"].sum().unstack(fill_value=0)

print(grouped)

# Plot grouped bar chart

plt.figure(figsize=(8,5))
grouped.plot(kind='bar', color=['lightcoral', 'skyblue'], edgecolor='black')
plt.title("Total Purchase by Category - Male vs Female")
plt.xlabel("Product Category")
plt.ylabel("Total Amount")
plt.xticks(rotation=0)
plt.legend(title="Gender")
plt.tight_layout()
plt.savefig("gender_amount_barchart.png")
plt.close()

# MLflow logging
mlflow.set_experiment("Total Amount_By_Gender")
with mlflow.start_run():
    mlflow.log_param("group_by", "Product Category_and_Gender")
    for category in grouped.index:
        for gender in grouped.columns:
            mlflow.log_metric(f"{category}_{gender}", float(grouped.loc[category, gender]))
    mlflow.log_artifact("gender_amount_barchart.png")

print("Chart saved as gender_amount_barchart.png")