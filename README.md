# Binary Classification with Logistic Regression
## Internship Task 4 - Machine Learning Project

### 🎯 Objective
Build a binary classifier using logistic regression to predict breast cancer malignancy using the Wisconsin Breast Cancer dataset.

### 🛠️ Tools Used
- **Scikit-learn**: Machine learning algorithms
- **Pandas**: Data manipulation and analysis
- **Matplotlib**: Data visualization
- **NumPy**: Numerical computing
- **Seaborn**: Statistical data visualization

### 📊 Dataset
**Breast Cancer Wisconsin Dataset**
- 569 samples
- 30 features (tumor characteristics)
- Binary target: Malignant (0) vs Benign (1)
- No missing values
- Built into scikit-learn

### 🚀 How to Run

#### Option 1: Python Script
```bash
python binary_classifier.py
```

#### Option 2: Jupyter Notebook
```bash
jupyter notebook binary_classifier_notebook.ipynb
```

### 📋 Project Structure
```
Task - 4/
├── binary_classifier.py          # Complete Python implementation
├── binary_classifier_notebook.ipynb  # Interactive Jupyter notebook
├── requirements.txt               # Python dependencies
└── README.md                     # This file
```

### 🔍 What You'll Learn

#### 1. **Binary Classification Fundamentals**
- Understanding the problem of classifying into two categories
- Real-world application in medical diagnosis

#### 2. **Logistic Regression**
- Mathematical foundation using sigmoid function
- Linear decision boundary in feature space
- Probabilistic interpretation of results

#### 3. **Data Preprocessing**
- Train-test split with stratification
- Feature standardization using StandardScaler
- Importance of scaling for logistic regression

#### 4. **Model Evaluation Metrics**
- **Accuracy**: Overall correctness
- **Precision**: Of predicted positives, how many were correct?
- **Recall**: Of actual positives, how many were found?
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under Receiver Operating Characteristic curve

#### 5. **Sigmoid Function Deep Dive**
- Mathematical formula: σ(z) = 1/(1+e^(-z))
- Properties: S-shaped curve, output range (0,1)
- Why it's perfect for probability estimation
- Visualization and interpretation

#### 6. **Classification Threshold Tuning**
- Default threshold: 0.5
- Impact on precision vs recall trade-off
- Finding optimal threshold for different business scenarios
- ROC space analysis

#### 7. **Model Interpretation**
- Understanding feature coefficients
- Positive vs negative coefficients
- Feature importance ranking
- Business insights from model weights

### 📈 Expected Results
- **Accuracy**: ~95-97%
- **ROC-AUC**: ~0.98-0.99
- **F1-Score**: ~0.95-0.97

### 🎤 Interview Preparation

After completing this project, you'll be able to answer:

1. **"Explain the sigmoid function and its role in logistic regression"**
   - Mathematical formula and properties
   - Why it maps any real number to (0,1)
   - S-shaped curve visualization

2. **"How do you evaluate a binary classifier?"**
   - Confusion matrix breakdown
   - Precision, recall, F1-score definitions
   - ROC curve and AUC interpretation

3. **"What's the difference between precision and recall?"**
   - Precision: Focus on false positives
   - Recall: Focus on false negatives
   - When to optimize for each

4. **"How would you handle class imbalance?"**
   - Threshold tuning
   - Different evaluation metrics
   - Sampling techniques

5. **"Why do we standardize features for logistic regression?"**
   - Scale sensitivity of gradient-based algorithms
   - Coefficient interpretation
   - Convergence speed

### 🔧 Installation

1. **Clone or download the project files**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the code:**
```bash
# For Python script
python binary_classifier.py

# For Jupyter notebook
jupyter notebook binary_classifier_notebook.ipynb
```

### 📚 Additional Resources
- [Scikit-learn Logistic Regression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Breast Cancer Wisconsin Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)
- [ROC Curves and AUC Explained](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc)

### 🏆 Key Achievements
✅ Successfully implemented binary classification
✅ Comprehensive model evaluation
✅ Mathematical understanding of sigmoid function
✅ Practical threshold tuning
✅ Model interpretation and feature analysis
✅ Professional code structure and documentation

---

**Note**: This project demonstrates fundamental machine learning concepts essential for data science roles. The code is production-ready with proper error handling, documentation, and visualization.