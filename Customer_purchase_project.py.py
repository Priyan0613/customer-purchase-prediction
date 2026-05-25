#!/usr/bin/env python
# coding: utf-8

# In[3]:


import pandas as pd


# In[5]:


import numpy as np


# In[22]:


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# In[9]:


# Step 1: Load the dataset
df = pd.read_csv(r"C:\Users\KIIT\Downloads\final_dataset.csv")  # Replace with your dataset

# Step 2: Data Preprocessing
# Handle missing values
df.fillna(df.median(), inplace=True)


# In[10]:


# Encode categorical variables
label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le


# In[12]:


# Feature selection (assuming 'Purchase' is the target variable)
X = df.drop(columns=['Revenue_given'])  # Replace 'Purchase' with actual target column
y = df['Revenue_given']


# In[13]:


# Normalize numerical data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# In[14]:


# Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


# In[24]:


# Convert target variable into categorical (binary)
y_train = (y_train > 0).astype(int)  # Ensure binary values
y_test = (y_test > 0).astype(int)

# Check for NaN values
X_train = np.nan_to_num(X_train)
X_test = np.nan_to_num(X_test)

# Train Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 4: Train a Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)


# In[28]:


# Step 5: Predictions and Evaluation
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Step 6: Feature Importance (using Logistic Regression Coefficients)
feature_importance = model.coef_[0]
feature_names = df.drop(columns=['Revenue_given']).columns

plt.figure(figsize=(10, 5))
sns.barplot(x=feature_importance, y=feature_names)
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Feature Importance in Predicting Purchase")
plt.show()

