import pandas as pd

X_train = pd.read_csv("X_train_ready.csv").drop(columns=["row_id"])
X_test = pd.read_csv("X_test_ready.csv").drop(columns=["row_id"])

y_train = pd.read_csv("y_train.csv")["G3"]
y_test = pd.read_csv("y_test.csv")["G3"]