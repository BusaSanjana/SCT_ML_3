# 🐶🐱 Dogs vs Cats Image Classification using Support Vector Machine (SVM)

## 📌 Overview

This project implements a **Support Vector Machine (SVM)** to classify images of **cats** and **dogs** using the Kaggle Dogs vs Cats dataset.

To improve the model's performance, **Histogram of Oriented Gradients (HOG)** feature extraction was used instead of raw pixel values. Feature scaling was performed using **StandardScaler**, and an **RBF Kernel SVM** was trained to classify unseen images.

This project was completed as part of the **SkillCraft Technology Machine Learning Internship (Task 3).**

---

# 🎯 Objective

Develop an image classification model that can accurately identify whether an input image belongs to a **Cat** or a **Dog** using classical Machine Learning techniques.

---

# 📂 Dataset

**Dataset:** Kaggle Dogs vs Cats Dataset
Download it from:

https://www.kaggle.com/competitions/dogs-vs-cats/data

After downloading, extract the dataset and place the training images inside:
```
train/
    cat.0.jpg
    cat.1.jpg
    ...
    dog.0.jpg
    dog.1.jpg
```

## Dataset Information
- 25,000 labeled images
- Binary Classification
- Classes:
  - Cat (0)
  - Dog (1)





---

# 🛠 Technologies Used

- Python
- NumPy
- OpenCV
- Scikit-learn
- Scikit-image
- Support Vector Machine (SVM)

---

# ⚙️ Project Workflow

```
Input Images
      │
      ▼
Resize Images (64 × 64)
      │
      ▼
Convert to Grayscale
      │
      ▼
Extract HOG Features
      │
      ▼
Feature Standardization
      │
      ▼
Train-Test Split (80:20)
      │
      ▼
Train SVM (RBF Kernel)
      │
      ▼
Prediction
      │
      ▼
Model Evaluation
```

---

# 🚀 Feature Engineering

Instead of training directly on raw pixel values, the project uses **Histogram of Oriented Gradients (HOG)** to extract meaningful edge and texture information from images.

Benefits of HOG:

- Captures object shape
- Reduces irrelevant pixel information
- Improves SVM classification performance
- Faster than deep learning models for small datasets

---

# 🤖 Machine Learning Model

Algorithm:

- Support Vector Machine (SVM)

Kernel:

- Radial Basis Function (RBF)

Feature Scaling:

- StandardScaler

Train-Test Split:

- 80% Training
- 20% Testing

---

# 📊 Model Performance

### Initial Model

Raw Pixels + Linear SVM

**Accuracy:** 54.5%

### Improved Model

HOG Features + StandardScaler + RBF SVM

**Final Accuracy:** **72%**

The improvements demonstrate the importance of feature engineering and proper preprocessing in classical Machine Learning.

---

# 📈 Evaluation Metrics

The model was evaluated using:

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score

---

# 📁 Project Structure

```
SCT_ML_3/
│
├── train/
├── svm_dog_cat.py
├── requirements.txt
├── README.md
```

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/SCT_ML_3.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python svm_dog_cat.py
```

---

# 📦 Requirements

```
numpy
opencv-python
scikit-learn
scikit-image
```

---

# 📚 Key Learning Outcomes

- Image preprocessing using OpenCV
- Feature extraction using HOG
- Binary image classification
- Support Vector Machine implementation
- Feature scaling with StandardScaler
- Model evaluation using classification metrics
- Importance of feature engineering in Machine Learning

---

# 🔮 Future Improvements

- Increase dataset size for training
- Hyperparameter tuning using GridSearchCV
- Experiment with different HOG parameters 
- Compare SVM with Random Forest and KNN
- Implement a Convolutional Neural Network (CNN) for higher accuracy

---

# 🙌 Acknowledgements

- SkillCraft Technology
- Kaggle Dogs vs Cats Dataset
- Scikit-learn Documentation
- OpenCV Documentation

---

# 👩‍💻 Author

B.Sanjana

B.Tech Computer Science Engineering

Aspiring Software Engineer | Machine Learning Enthusiast