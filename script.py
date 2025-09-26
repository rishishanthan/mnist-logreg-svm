import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from sklearn.svm import SVC
import matplotlib.pyplot as plt

# -------------------------------
# Utility functions
# -------------------------------


def sigmoid(z):
    # numerically stable sigmoid
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def softmax(Z):
    # Z: (N, K) logits
    Z_max = np.max(Z, axis=1, keepdims=True)
    expZ = np.exp(Z - Z_max)
    return expZ / np.sum(expZ, axis=1, keepdims=True)


# -------------------------------
# Data prep
# -------------------------------


def preprocess():
    """
    Loads mnist_all.mat and returns train/val/test splits with basic feature
    selection and normalization as commonly used in CSE 574.

    Returns:
        train_data  : (N_train, D)
        train_label : (N_train, 1)
        validation_data  : (N_val, D)
        validation_label : (N_val, 1)
        test_data   : (N_test, D)
        test_label  : (N_test, 1)
    """
    mat = loadmat("mnist_all.mat")  # file must be in the same directory

    # Build raw train/test arrays per-digit
    n_feature = 784  # 28x28
    n_validation = 1000  # per class for validation

    # Validation
    validation_data = np.zeros((10 * n_validation, n_feature))
    for i in range(10):
        imgs = mat[f"train{i}"]
        validation_data[i * n_validation : (i + 1) * n_validation, :] = imgs[
            :n_validation, :
        ]

    validation_label = np.zeros((10 * n_validation, 1))
    for i in range(10):
        validation_label[i * n_validation : (i + 1) * n_validation, 0] = i

    # Training (remaining after removing validation portion)
    n_train = 0
    for i in range(10):
        n_train += mat[f"train{i}"].shape[0] - n_validation

    train_data = np.zeros((n_train, n_feature))
    train_label = np.zeros((n_train, 1))
    idx = 0
    for i in range(10):
        imgs = mat[f"train{i}"]
        cur = imgs[n_validation:, :]
        m = cur.shape[0]
        train_data[idx : idx + m, :] = cur
        train_label[idx : idx + m, 0] = i
        idx += m

    # Testing
    n_test = sum(mat[f"test{i}"].shape[0] for i in range(10))
    test_data = np.zeros((n_test, n_feature))
    test_label = np.zeros((n_test, 1))
    idx = 0
    for i in range(10):
        imgs = mat[f"test{i}"]
        m = imgs.shape[0]
        test_data[idx : idx + m, :] = imgs
        test_label[idx : idx + m, 0] = i
        idx += m

    # Feature selection: remove columns with zero variance across the entire training set
    all_train = train_data
    std_mask = np.std(all_train, axis=0) > 1e-8
    train_data = train_data[:, std_mask]
    validation_data = validation_data[:, std_mask]
    test_data = test_data[:, std_mask]

    # Normalize to [0,1]
    train_data = train_data / 255.0
    validation_data = validation_data / 255.0
    test_data = test_data / 255.0

    return (
        train_data,
        train_label.astype(int),
        validation_data,
        validation_label.astype(int),
        test_data,
        test_label.astype(int),
    )


# -------------------------------
# One-vs-all Logistic Regression
# -------------------------------


def blrObjFunction(initialWeights, *args):
    """
    Binary logistic regression objective + gradient (cross-entropy) for one-vs-all.

    Args:
        initialWeights: (D+1,) flattened
        train_data: (N, D)  -- WITHOUT bias
        labeli:     (N, 1) of {0,1}
    Returns:
        error      : scalar
        error_grad : flattened (D+1,)
    """
    train_data, labeli = args
    N, D = train_data.shape
    w = initialWeights.reshape(D + 1, 1)

    # add bias
    X = np.hstack([np.ones((N, 1)), train_data])  # (N, D+1)
    y = labeli.reshape(N, 1)

    # predictions
    theta = sigmoid(X @ w)  # (N,1)

    # cross-entropy
    eps = 1e-12
    error = -(1.0 / N) * np.sum(
        y * np.log(theta + eps) + (1 - y) * np.log(1 - theta + eps)
    )

    # gradient
    grad = (1.0 / N) * (X.T @ (theta - y))  # (D+1,1)
    return error, grad.flatten()


def blrPredict(W, data):
    """
    Predict labels with one-vs-all LR.

    Args:
        W   : (D+1, K) weight matrix (each column for one class)
        data: (N, D)   -- WITHOUT bias
    Returns:
        label: (N,1) predicted digit (0..9)
    """
    N, D = data.shape
    X = np.hstack([np.ones((N, 1)), data])  # (N, D+1)
    probs = sigmoid(X @ W)  # (N, K)
    preds = np.argmax(probs, axis=1).reshape(N, 1)
    return preds


# -------------------------------
# Multiclass Logistic Regression (Softmax) -- Extra Credit
# -------------------------------


def mlrObjFunction(initialWeights, *args):
    """
    Softmax multiclass LR objective + gradient.

    Args:
        initialWeights: ((D+1)*K,) flattened
        train_data    : (N,D)
        Y_onehot      : (N,K) 1-of-K
    Returns:
        error, grad.flatten()
    """
    train_data, Y = args
    N, D = train_data.shape
    K = Y.shape[1]

    W = initialWeights.reshape(D + 1, K)  # (D+1,K)
    X = np.hstack([np.ones((N, 1)), train_data])  # (N, D+1)

    logits = X @ W  # (N,K)
    P = softmax(logits)  # (N,K)

    eps = 1e-12
    error = -(1.0 / N) * np.sum(Y * np.log(P + eps))

    grad = (1.0 / N) * (X.T @ (P - Y))  # (D+1,K)
    return error, grad.flatten()


def mlrPredict(W, data):
    """
    Predict with softmax LR.

    Args:
        W   : (D+1,K)
        data: (N,D)
    Returns:
        label: (N,1)
    """
    N, D = data.shape
    X = np.hstack([np.ones((N, 1)), data])
    logits = X @ W
    P = softmax(logits)
    preds = np.argmax(P, axis=1).reshape(N, 1)
    return preds


# -------------------------------
# Main training / evaluation
# -------------------------------


def main():
    # Load & preprocess
    train_data, train_label, val_data, val_label, test_data, test_label = preprocess()
    N, D = train_data.shape
    K = 10

    # ----- One-vs-all Logistic Regression -----
    print("\n-------------- Logistic Regression (One-vs-All) --------------")
    W = np.zeros((D + 1, K))
    initialWeights = np.zeros((D + 1, 1))
    opts = {"maxiter": 100}

    for k in range(K):
        yk = (train_label.reshape(-1) == k).astype(int).reshape(-1, 1)
        args = (train_data, yk)
        result = minimize(
            blrObjFunction,
            initialWeights.flatten(),
            jac=True,
            args=args,
            method="CG",
            options=opts,
        )
        W[:, k] = result.x

    # Evaluate
    for split_name, X, y in [
        ("Training", train_data, train_label),
        ("Validation", val_data, val_label),
        ("Testing", test_data, test_label),
    ]:
        pred = blrPredict(W, X)
        acc = 100.0 * np.mean((pred == y).astype(float))
        print(f"{split_name} set Accuracy: {acc:.2f}%")

    # ----- Support Vector Machines -----
    print("\n-------------- SVM -------------------\n")

    def eval_svm(model, name):
        model.fit(train_data, train_label.ravel())
        acc_tr = 100.0 * model.score(train_data, train_label.ravel())
        acc_val = 100.0 * model.score(val_data, val_label.ravel())
        acc_te = 100.0 * model.score(test_data, test_label.ravel())
        print(
            f"{name}\n  Train: {acc_tr:.2f}%  Val: {acc_val:.2f}%  Test: {acc_te:.2f}%"
        )
        return acc_tr, acc_val, acc_te

    # Linear kernel (default C=1.0, gamma ignored)
    eval_svm(SVC(kernel="linear"), "SVM (linear)")

    # RBF gamma=1
    eval_svm(SVC(kernel="rbf", gamma=1.0), "SVM (RBF, gamma=1)")

    # RBF default gamma ('scale')
    eval_svm(SVC(kernel="rbf"), "SVM (RBF, default gamma)")

    # RBF default gamma with varying C
    Cs = list(range(1, 101, 10))  # 1,10,20,...,100
    accs_train, accs_val, accs_test = [], [], []
    for C in Cs:
        tr, va, te = eval_svm(
            SVC(kernel="rbf", C=C), f"SVM (RBF, default gamma, C={C})"
        )
        accs_train.append(tr)
        accs_val.append(va)
        accs_test.append(te)

    # Plot accuracy vs C (validation & test shown)
    plt.figure()
    plt.plot(Cs, accs_val, marker="o", label="Validation")
    plt.plot(Cs, accs_test, marker="s", label="Test")
    plt.xlabel("C")
    plt.ylabel("Accuracy (%)")
    plt.title("SVM RBF (default gamma): Accuracy vs C")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("svm_c_vs_accuracy.png", dpi=150)
    print("Saved plot: svm_c_vs_accuracy.png")

    # ----- Multiclass Logistic Regression (Softmax) -----
    print("\n-------------- Multiclass Logistic Regression (Softmax) --------------")
    Y = np.eye(K)[train_label.reshape(-1)]  # (N,K)
    initial_W = np.zeros(((D + 1) * K,))
    opts_b = {"maxiter": 100}
    res = minimize(
        mlrObjFunction,
        initial_W,
        jac=True,
        args=(train_data, Y),
        method="CG",
        options=opts_b,
    )
    W_softmax = res.x.reshape(D + 1, K)

    for split_name, X, y in [
        ("Training", train_data, train_label),
        ("Validation", val_data, val_label),
        ("Testing", test_data, test_label),
    ]:
        pred = mlrPredict(W_softmax, X)
        acc = 100.0 * np.mean((pred == y).astype(float))
        print(f"{split_name} set Accuracy (Softmax): {acc:.2f}%")


if __name__ == "__main__":
    main()
