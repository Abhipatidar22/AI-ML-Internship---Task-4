# Binary Classifier using Logistic Regression
# Internship Task 4 - Machine Learning Project

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, classification_report, 
                           precision_score, recall_score, roc_auc_score, 
                           roc_curve, accuracy_score)
from sklearn.metrics import ConfusionMatrixDisplay
import warnings
warnings.filterwarnings('ignore')

class BinaryClassifier:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self):
        """Load the Breast Cancer Wisconsin Dataset"""
        print("Loading Breast Cancer Wisconsin Dataset...")
        data = load_breast_cancer()
        
        # Create DataFrame
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        
        print(f"Dataset shape: {df.shape}")
        print(f"Target distribution:\n{df['target'].value_counts()}")
        print(f"Target names: {data.target_names}")
        
        return df, data
    
    def explore_data(self, df):
        """Explore and visualize the dataset"""
        print("\n" + "="*50)
        print("DATA EXPLORATION")
        print("="*50)
        
        # Basic info
        print(f"Dataset Info:")
        print(f"- Shape: {df.shape}")
        print(f"- Missing values: {df.isnull().sum().sum()}")
        print(f"- Data types: {df.dtypes.value_counts().to_dict()}")
        
        # Target distribution
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        df['target'].value_counts().plot(kind='bar', color=['salmon', 'lightblue'])
        plt.title('Target Distribution')
        plt.xlabel('Target (0: Malignant, 1: Benign)')
        plt.ylabel('Count')
        plt.xticks(rotation=0)
        
        # Feature correlation heatmap (top 10 features)
        plt.subplot(1, 2, 2)
        corr_matrix = df.iloc[:, :10].corr()
        sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0)
        plt.title('Feature Correlation Heatmap (First 10 features)')
        
        plt.tight_layout()
        plt.show()
        
        return df
    
    def preprocess_data(self, df):
        """Prepare data for training"""
        print("\n" + "="*50)
        print("DATA PREPROCESSING")
        print("="*50)
        
        # Separate features and target
        X = df.drop('target', axis=1)
        y = df['target']
        
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set size: {self.X_train.shape}")
        print(f"Testing set size: {self.X_test.shape}")
        
        # Standardize features
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("Features standardized successfully!")
        
        # Show standardization effect
        print(f"\nBefore standardization - Mean: {self.X_train.mean().mean():.2f}, Std: {self.X_train.std().mean():.2f}")
        print(f"After standardization - Mean: {self.X_train_scaled.mean():.2f}, Std: {self.X_train_scaled.std():.2f}")
        
    def train_model(self):
        """Train the Logistic Regression model"""
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Initialize and train the model
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.model.fit(self.X_train_scaled, self.y_train)
        
        print("Logistic Regression model trained successfully!")
        print(f"Model coefficients shape: {self.model.coef_.shape}")
        print(f"Model intercept: {self.model.intercept_[0]:.4f}")
        
    def evaluate_model(self):
        """Evaluate the model performance"""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Make predictions
        y_pred = self.model.predict(self.X_test_scaled)
        y_pred_proba = self.model.predict_proba(self.X_test_scaled)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"ROC-AUC Score: {roc_auc:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        # Visualize results
        self.plot_evaluation_metrics(y_pred, y_pred_proba)
        
        return y_pred, y_pred_proba
    
    def plot_evaluation_metrics(self, y_pred, y_pred_proba):
        """Plot evaluation metrics"""
        plt.figure(figsize=(15, 5))
        
        # Confusion Matrix
        plt.subplot(1, 3, 1)
        cm = confusion_matrix(self.y_test, y_pred)
        ConfusionMatrixDisplay(confusion_matrix=cm, 
                             display_labels=['Malignant', 'Benign']).plot(ax=plt.gca())
        plt.title('Confusion Matrix')
        
        # ROC Curve
        plt.subplot(1, 3, 2)
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        
        # Prediction Probability Distribution
        plt.subplot(1, 3, 3)
        plt.hist(y_pred_proba[self.y_test == 0], bins=20, alpha=0.7, 
                label='Malignant', color='red')
        plt.hist(y_pred_proba[self.y_test == 1], bins=20, alpha=0.7, 
                label='Benign', color='blue')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Probability Distribution')
        plt.legend()
        plt.axvline(x=0.5, color='black', linestyle='--', label='Default Threshold')
        
        plt.tight_layout()
        plt.show()
    
    def explain_sigmoid_function(self):
        """Explain and visualize the sigmoid function"""
        print("\n" + "="*50)
        print("SIGMOID FUNCTION EXPLANATION")
        print("="*50)
        
        print("The sigmoid function is the core of logistic regression.")
        print("Formula: σ(z) = 1 / (1 + e^(-z))")
        print("Where z = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ")
        print("\nKey properties:")
        print("- Output range: (0, 1)")
        print("- S-shaped curve")
        print("- Maps any real number to a probability")
        print("- Default threshold: 0.5 for binary classification")
        
        # Visualize sigmoid function
        z = np.linspace(-10, 10, 100)
        sigmoid = 1 / (1 + np.exp(-z))
        
        plt.figure(figsize=(10, 6))
        plt.plot(z, sigmoid, 'b-', linewidth=2, label='Sigmoid Function')
        plt.axhline(y=0.5, color='r', linestyle='--', label='Threshold = 0.5')
        plt.axvline(x=0, color='g', linestyle='--', alpha=0.7)
        plt.xlabel('z (Linear Combination)')
        plt.ylabel('σ(z) (Probability)')
        plt.title('Sigmoid Function')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.ylim(-0.1, 1.1)
        plt.show()
    
    def tune_threshold(self, y_pred_proba):
        """Tune the classification threshold"""
        print("\n" + "="*50)
        print("THRESHOLD TUNING")
        print("="*50)
        
        thresholds = np.arange(0.1, 1.0, 0.1)
        metrics = []
        
        for threshold in thresholds:
            y_pred_thresh = (y_pred_proba >= threshold).astype(int)
            
            accuracy = accuracy_score(self.y_test, y_pred_thresh)
            precision = precision_score(self.y_test, y_pred_thresh)
            recall = recall_score(self.y_test, y_pred_thresh)
            
            metrics.append({
                'threshold': threshold,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall
            })
        
        metrics_df = pd.DataFrame(metrics)
        print("Threshold Tuning Results:")
        print(metrics_df.round(4))
        
        # Plot threshold tuning results
        plt.figure(figsize=(10, 6))
        plt.plot(metrics_df['threshold'], metrics_df['accuracy'], 'o-', label='Accuracy')
        plt.plot(metrics_df['threshold'], metrics_df['precision'], 's-', label='Precision')
        plt.plot(metrics_df['threshold'], metrics_df['recall'], '^-', label='Recall')
        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.title('Performance Metrics vs Threshold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Find optimal threshold (maximize F1-score)
        f1_scores = 2 * (metrics_df['precision'] * metrics_df['recall']) / (metrics_df['precision'] + metrics_df['recall'])
        best_threshold_idx = f1_scores.idxmax()
        best_threshold = metrics_df.loc[best_threshold_idx, 'threshold']
        
        print(f"\nOptimal threshold (based on F1-score): {best_threshold:.1f}")
        print(f"F1-score at optimal threshold: {f1_scores.iloc[best_threshold_idx]:.4f}")
        
        return best_threshold
    
    def run_complete_analysis(self):
        """Run the complete binary classification analysis"""
        print("BINARY CLASSIFICATION WITH LOGISTIC REGRESSION")
        print("=" * 60)
        
        # Step 1: Load and explore data
        df, data = self.load_data()
        df = self.explore_data(df)
        
        # Step 2: Preprocess data
        self.preprocess_data(df)
        
        # Step 3: Train model
        self.train_model()
        
        # Step 4: Evaluate model
        y_pred, y_pred_proba = self.evaluate_model()
        
        # Step 5: Explain sigmoid function
        self.explain_sigmoid_function()
        
        # Step 6: Tune threshold
        best_threshold = self.tune_threshold(y_pred_proba)
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        print("Summary of what we learned:")
        print("- Binary classification using Logistic Regression")
        print("- Data preprocessing and feature standardization")
        print("- Model evaluation with multiple metrics")
        print("- Confusion matrix analysis")
        print("- ROC-AUC evaluation")
        print("- Sigmoid function explanation and visualization")
        print("- Threshold tuning for optimal performance")

# Run the analysis
if __name__ == "__main__":
    classifier = BinaryClassifier()
    classifier.run_complete_analysis()