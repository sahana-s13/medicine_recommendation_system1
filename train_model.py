import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
data = pd.read_csv('data/training.csv')

# Separate features and target
X = data.iloc[:, :-1]   # all columns except last
y = data.iloc[:, -1].astype(str).str.strip()    # prognosis column

# Encode target (disease names -> integers)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=20)

# Train MultinomialNB (handles partial 1-3 symptom queries far better than linear SVC)
model = MultinomialNB(alpha=0.5)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"Validation accuracy: {acc:.4f}")

# Save model and encoder
with open('models/svc_model.pkl', 'wb') as f:
    pickle.dump((model, encoder, X.columns.tolist()), f)   # also save feature names

print("Model trained and saved.")