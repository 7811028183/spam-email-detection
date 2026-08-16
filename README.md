# 📧 Spam Email Detection

A Machine Learning project that classifies messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP).

## 🚀 Project Overview

This project uses **TF-IDF Vectorization** to convert text messages into numerical features and **Logistic Regression** to classify messages.

The model predicts whether a new message is:

* 🚨 Spam
* ✅ Ham (Not Spam)

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

## 🤖 Machine Learning Algorithm

**Logistic Regression**

### Text Processing

**TF-IDF Vectorization**

TF-IDF converts text into numerical features that can be used by the Machine Learning model.

## 🔄 Project Workflow

1. Load the message dataset
2. Separate messages and labels
3. Convert text into TF-IDF features
4. Split the dataset into training and testing data
5. Train the Logistic Regression model
6. Make predictions
7. Evaluate model performance
8. Test new messages
9. Display the confusion matrix

## 📈 Model Evaluation

The model is evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

### Example Result

```text
Accuracy: 1.00

Precision: 1.00
Recall: 1.00
F1 Score: 1.00
```

> Note: The dataset used in this project is small, so the result should not be considered representative of real-world performance.

## 🧪 Example Predictions

### Spam Message

```text
Message:
Congratulations! You won a free prize. Claim now!

Prediction:
spam
```

### Normal Message

```text
Message:
Please send me the project report by tomorrow.

Prediction:
ham
```

## 📊 Confusion Matrix

The project generates a confusion matrix to visualize the classification results.

Example:

```text
[[3 0]
 [0 3]]
```

## 📂 Project Structure

```text
spam-email-detection/
│
├── spam_email_detection.py
├── spam_data.csv
├── README.md
└── requirements.txt
```

## 🎯 Project Goal

The goal of this project is to demonstrate how Natural Language Processing and Machine Learning can be used to automatically detect unwanted spam messages.

## 🚀 Future Improvements

* Use a larger real-world email dataset
* Add more text preprocessing
* Compare multiple Machine Learning algorithms
* Build a web interface for real-time spam detection
* Improve model performance with more training data
