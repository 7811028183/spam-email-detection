# Spam Email Detection
# Machine Learning + NLP Project

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay


# 1. Load Dataset
data = pd.read_csv("spam_data.csv")

print("Dataset loaded successfully!")
print("\nFirst 5 records:")
print(data.head())


# 2. Separate Features and Target
X = data["message"]
y = data["label"]


# 3. Convert Text into Numerical Features
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)


# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. Create Model
model = LogisticRegression()


# 6. Train Model
model.fit(X_train, y_train)

print("\nModel trained successfully!")


# 7. Make Predictions
y_pred = model.predict(X_test)


# 8. Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"Accuracy: {accuracy:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# 9. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# 10. Test New Messages

new_messages = [
    "Congratulations! You won a free prize. Claim now!",
    "Please send me the project report by tomorrow."
]

new_messages_vectorized = vectorizer.transform(new_messages)

predictions = model.predict(new_messages_vectorized)

print("\nNew Message Predictions:")

for message, prediction in zip(new_messages, predictions):
    print(f"\nMessage: {message}")
    print(f"Prediction: {prediction}")


# 11. Visualization
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["ham", "spam"]
)

disp.plot()

plt.title("Spam Email Detection - Confusion Matrix")
plt.tight_layout()
plt.show()