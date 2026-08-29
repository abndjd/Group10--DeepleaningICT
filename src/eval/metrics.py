import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

CLASS_NAMES = ["NO-SPAM", "SPAM-1", "SPAM-2", "SPAM-3"]

def evaluate_predictions(y_true, y_pred):
    results = {}
    results['Accuracy'] = accuracy_score(y_true, y_pred)
    
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    results['Macro-Precision'], results['Macro-Recall'], results['Macro-F1'] = macro_p, macro_r, macro_f1
    
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    results['Weighted-F1'] = weighted_f1
    
    per_class_p, per_class_r, per_class_f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0
    )
    
    results['Per-Class'] = {}
    for i, class_name in enumerate(CLASS_NAMES):
        results['Per-Class'][class_name] = {
            'Precision': per_class_p[i],
            'Recall': per_class_r[i],
            'F1-Score': per_class_f1[i],
            'Support': support[i]
        }
    return results
