import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    #classification_report,
    #confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

def record_experiment(
                        experiment_results,
                        exp_name,
                        model_name,
                        features,
                        preprocessing,
                        y_true,
                        y_pred,
                        runtime
                    ):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    accuracy = accuracy_score(y_true, y_pred)
    #conf_matrix = confusion_matrix(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1_score_value = f1_score(y_true, y_pred)
    errors = int((y_true != y_pred).sum())

    record = {
        'experiment_id': exp_name,
        'experiment_name': exp_name,
        'model': model_name,
        'features': features,
        'preprocessing': preprocessing,
        'accuracy': accuracy,
        #'confusion_matrix': conf_matrix,
        'precision': precision,
        'recall': recall,
        'f1': f1_score_value,
        'errors': errors,
        'runtime': runtime,
    }

    return pd.concat([experiment_results, pd.DataFrame([record])])
