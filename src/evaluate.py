import numpy as np
import time
import torch
import psutil
from typing import Dict, Any

def compute_metrics(eval_pred):
    """Metrics calculation for HuggingFace Trainer if needed."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}

def profile_compute_cost(fn, *args, **kwargs) -> Dict[str, Any]:
    """Profiles execution time and memory."""
    process = psutil.Process()
    # Memory before
    mem_before = process.memory_info().rss / (1024 * 1024) # MB
    
    start_time = time.time()
    result = fn(*args, **kwargs)
    end_time = time.time()
    
    # Memory after
    mem_after = process.memory_info().rss / (1024 * 1024) # MB
    
    return {
        "execution_time_s": end_time - start_time,
        "memory_used_mb": max(0, mem_after - mem_before),
        "result": result
    }

def calculate_classification_metrics(y_true, y_pred) -> Dict[str, float]:
    """Computes standard classification metrics."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
