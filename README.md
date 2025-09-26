# MNIST Classification with Logistic Regression and SVM (CSE 574 Project 4)

This project implements and evaluates **classical machine learning models** for digit classification on the MNIST dataset.  

---

## 📌 Project Overview
The goal of this project is to compare different classifiers on MNIST and study their performance:
- **Binary Logistic Regression (One-vs-All)**
- **Support Vector Machines (SVM)**
  - Linear kernel
  - RBF kernel (γ = 1)
  - RBF kernel (default γ = `scale`)
  - RBF kernel with different regularization strengths (C ∈ {1,11,21,...,91})
- **Multiclass Logistic Regression (Softmax)** *(Extra Credit)*

The dataset was preprocessed by:
- Splitting into training, validation, and testing sets  
- Removing features with near-zero variance  
- Normalizing pixel values to [0,1]

---

## ⚙️ Implementation Details
- **Language**: Python 3  
- **Libraries Used**:  
  - `numpy`, `scipy` (optimization, loading `.mat` data)  
  - `scikit-learn` (SVM models, evaluation metrics)  
  - `matplotlib` (plotting SVM C vs Accuracy)

### Logistic Regression
- Implemented using gradient-based optimization (`scipy.optimize.minimize`)  
- Trained 10 one-vs-all classifiers for digits 0–9  
- Also implemented **multiclass logistic regression with softmax** for extra credit.

### Support Vector Machines
- Used `sklearn.svm.SVC`  
- Compared linear vs RBF kernels  
- Demonstrated overfitting with γ=1 (100% training accuracy, but poor validation/test)  
- Performed a **C-sweep** (1–100) to identify best generalization.

---

## 📊 Results

| Model                          | Train Acc | Val Acc | Test Acc |
|--------------------------------|-----------|---------|----------|
| Logistic Regression (OvA)      | 92.71%    | 91.44%  | 91.95%   |
| Softmax Logistic Regression    | 93.45%    | 92.47%  | 92.60%   |
| SVM (Linear Kernel)            | 97.29%    | 93.64%  | 93.78%   |
| SVM (RBF, γ=1)                 | 100%      | 15.48%  | 17.14%   |
| SVM (RBF, γ=default, C=1)      | 98.98%    | 97.89%  | 97.87%   |
| SVM (RBF, γ=default, C=11)     | 100%      | 98.44%  | 98.32%   |
| SVM (RBF, γ=default, C≥21)     | 100%      | 98.44%  | 98.31%   |

✅ **Best model**: SVM (RBF kernel, default γ, C=11)  
- Validation Accuracy: **98.44%**  
- Test Accuracy: **98.32%**

---

## 📈 Figures

- **SVM Accuracy vs. C**  

  ![SVM Accuracy Curve](svm_c_vs_accuracy.png)

*(Place this figure in the root of the repo. GitHub will render it automatically.)*

---

## 🚀 How to Run
1. Clone the repo:
   ```bash
   git clone https://github.com/rishishanthan/mnist-logreg-svm.git
   cd mnist-logreg-svm
   ```
2. Install requirements:
   pip install numpy scipy scikit-learn matplotlib
3. Run the script:
   python3 script.py
4. Outputs:
   - Accuracy for each model (printed to console)
   - svm_c_vs_accuracy.png (plot saved to repo)

## 🏆 Key Takeaways

- Logistic Regression provides a baseline ~92% accuracy.
- Linear SVM improves performance to ~94%.
- RBF SVM (default γ) significantly outperforms, reaching 98%+ accuracy.
- RBF SVM with γ=1 severely overfits, illustrating the importance of hyperparameter tuning.
- Softmax LR performs comparably to OvA LR, slightly better.
