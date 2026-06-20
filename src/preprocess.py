"""Stage 2 - preprocess: cleaning + feature engineering + split."""
import pandas as pd
from sklearn.model_selection import train_test_split

def preprocess(df: pd.DataFrame, test_size: float, random_state: int):
    # 1. TotalCharges coerce to numeric and drop NA
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges'])
    
    # 2. Add engineered feature
    df['tenure_years'] = df['tenure'] / 12.0
    
    # 3. Drop unnecessary columns
    df = df.drop(columns=['customerID'])
    
    # 4. Encode text columns. Target is Churn (Yes/No) -> 1/0
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    X = df.drop(columns=['Churn'])
    
    X = pd.get_dummies(X, drop_first=True)
    
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
