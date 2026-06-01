import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame
from sklearn.metrics import mean_absolute_error, mean_squared_error

class UniversalAuditor:
    def __init__(self, df, y_true, y_pred, sensitive_feature):
        self.df = df.copy()
        self.y_true = y_true
        self.y_pred = y_pred
        self.sensitive_feature = sensitive_feature

    def compute_bias_metrics(self):
        metrics_dict = {
            'MAE': mean_absolute_error,
            'RMSE': lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)),
            'Avg_Prediction': lambda yt, yp: np.mean(yp)
        }
        
        metric_frame = MetricFrame(
            metrics=metrics_dict,
            y_true=self.y_true,
            y_pred=self.y_pred,
            sensitive_features=self.df[self.sensitive_feature]
        )
        
        return metric_frame.by_group, metric_frame.difference()['MAE']