# AI-project: Fake Social Media Profile Detection

MSc Cyber Security – Semester Project

A machine learning system that detects fake/bot social media profiles using a combination of classical ML algorithms and a deep learning neural network, trained on profile-level behavioral features.

## Overview

Fake and bot accounts on social media platforms are a major vector for scams, misinformation, and spam. This project builds and compares multiple classification models to automatically distinguish real profiles from fake ones, based on structural and behavioral signals such as username patterns, bio length, follower ratios, and account privacy settings.

## Features

- Trains and benchmarks four classical ML models: Random Forest, Gradient Boosting, XGBoost, and SVM (RBF kernel)
- Trains a custom Artificial Neural Network (ANN) using TensorFlow/Keras with dropout regularization
- Automatically selects the best-performing model based on test accuracy
- Generates evaluation visuals: ROC curve comparison, accuracy bar chart, and confusion matrix for the best model
- Saves the trained model and scaler for reuse
- Includes an interactive CLI tool to predict whether a given profile is real or fake based on user-entered details

## Features Used for Classification

- Presence of profile picture
- Number ratio in username
- Number of words in full name
- Number ratio in full name
- Whether full name matches username
- Bio/description length
- Presence of external URL
- Account privacy status (private/public)
- Post count
- Follower count
- Following count

## Tech Stack

Python, scikit-learn, XGBoost, TensorFlow/Keras, pandas, NumPy, Matplotlib, Seaborn

## Requirements

```
pandas
numpy
scikit-learn
xgboost
tensorflow
matplotlib
seaborn
joblib
```

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/Raj110204/AI-project.git
cd AI-project

# 2. Create and activate a virtual environment
python -m venv venv

# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install pandas numpy scikit-learn xgboost tensorflow matplotlib seaborn joblib

# 4. Run training
python train_model.py
```

The script trains all models on `test.csv`, displays accuracy/ROC/confusion matrix plots, saves the best model as `best_model.pkl` (or `best_ann_model.h5` if the ANN performs best), and then launches an interactive prompt where you can enter profile details to get a real/fake prediction.

## Project Structure

```
├── train_model.py     # Data loading, model training, evaluation, and interactive prediction
├── test.csv            # Profile feature dataset
├── best_model.pkl       # Saved best-performing trained model
└── README.md
```

## Results

The script automatically reports accuracy and classification metrics for each model and highlights the best performer, with a target benchmark of 90%+ accuracy.

## Notes

This project was built as part of MSc Cyber Security coursework to explore how classical machine learning and deep learning approaches compare for behavioral classification tasks in a security context.# AI-project
