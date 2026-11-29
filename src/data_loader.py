import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data(filepath: str = "creditcard/creditcard.csv", random_state: int = 42):
    
    dataset = pd.read_csv(filepath)
    
    X = dataset.drop(columns=["Class"])
    y = dataset["Class"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=0.15,
        random_state=random_state,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=0.15 / 0.85,
        random_state=random_state,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test