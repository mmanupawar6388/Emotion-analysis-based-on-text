import pandas as pd

try:
    df = pd.read_csv('emotion_sentimen_dataset.csv')
    print(f"Total rows: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    print("\nUnique Emotions:")
    print(df['Emotion'].value_counts())
    
    # Check for missing values
    print("\nMissing values:")
    print(df.isnull().sum())
    
except Exception as e:
    print(f"Error reading file: {e}")
