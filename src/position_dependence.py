import numpy as np
from utils import run_minirocket

def compute_position_dependence(X_train, y_train, X_test, y_test, min_length=50):
    
    n = X_train.shape[1]
    
    # If too short, skip test
    if n // 2 < min_length:
        return 0.0  # treat as position-independent
    
    # Split
    X_train_first = X_train[:, :n//2]
    X_train_second = X_train[:, n//2:]
    
    X_test_first = X_test[:, :n//2]
    X_test_second = X_test[:, n//2:]
    
    try:
        acc_first = run_minirocket(X_train_first, y_train, X_test_first, y_test)
        acc_second = run_minirocket(X_train_second, y_train, X_test_second, y_test)
        
        diff = abs(acc_first - acc_second)
    
    except Exception as e:
        print("Skipping dataset due to error:", e)
        return 0.0
    
    return diff