# Student Performance Dataset Preparation

# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split

# Step 2: Create dataset
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 2, 5, 9],
    'Attendance': [60, 65, 70, 75, 80, 85, 90, 55, 78, 95],
    'Department': [
        'CSE', 'ECE', 'IT', 'CSE', 'ECE',
        'IT', 'CSE', 'ECE', 'IT', 'CSE'
    ],
    'Marks': [30, 40, 45, 55, 65, 75, 85, 35, 60, 95]
}

df = pd.DataFrame(data)

# Step 3: Display dataset
print("Student Performance Dataset:")
print(df)

# Step 4: Inspect dataset
print("\nDataset Information:")
print(df.info())

print("\nStatistical Description:")
print(df.describe())

# Step 5: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 6: Handle missing values
df['Study_Hours'] = df['Study_Hours'].fillna(
    df['Study_Hours'].median()
)

df['Attendance'] = df['Attendance'].fillna(
    df['Attendance'].median()
)

df['Department'] = df['Department'].fillna(
    df['Department'].mode()[0]
)

df['Marks'] = df['Marks'].fillna(
    df['Marks'].median()
)

# Step 7: Encode categorical feature
df = pd.get_dummies(
    df,
    columns=['Department'],
    dtype=int
)

print("\nEncoded Dataset:")
print(df)

# Step 8: Select features (X) and target (y)
X = df.drop('Marks', axis=1)
y = df['Marks']

print("\nFeatures (X):")
print(X)

print("\nTarget (y):")
print(y)

# Step 9: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 10: Display split data
print("\nTraining Features:")
print(X_train)

print("\nTesting Features:")
print(X_test)

print("\nTraining Target:")
print(y_train)

print("\nTesting Target:")
print(y_test)

print("\nDataset preparation completed successfully!")
