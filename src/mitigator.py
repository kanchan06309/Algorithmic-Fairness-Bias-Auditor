import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

class BiasMitigationEngine:
    def __init__(self, X_train, y_train, sensitive_feature_train):
        self.X_train = X_train.copy()
        self.y_train = y_train
        self.sensitive_feature = sensitive_feature_train

    def compute_fairness_weights(self):
        """
        Calculates mathematical weights to balance demographic groups.
        Formula: Weight = Total_Samples / (Num_Groups * Group_Count)
        """
        total_samples = len(self.X_train)
        groups = self.X_train[self.sensitive_feature]
        group_counts = groups.value_counts()
        num_groups = len(group_counts)
        
        # Map calculated balanced weights back to each row index
        weights = total_samples / (num_groups * groups.map(group_counts))
        return weights

    def train_fair_model(self):
        """Trains a new model forced to prioritize demographic equity."""
        sample_weights = self.compute_fairness_weights()
        
        # Initialize an optimized regressor
        fair_model = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
        
        # Train the model incorporating the fairness sample weights
        # Any feature dropped to avoid direct proxy leaks should be handled here
        X_train_clean = self.X_train.drop(columns=[self.sensitive_feature], errors='ignore')
        
        fair_model.fit(X_train_clean, self.y_train, sample_weight=sample_weights)
        return fair_model