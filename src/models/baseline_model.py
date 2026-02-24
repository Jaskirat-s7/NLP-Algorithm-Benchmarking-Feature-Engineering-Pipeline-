from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import time
from typing import Tuple, Dict, Any

class BaselineModel:
    def __init__(self, random_state: int = 42):
        self.model = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
            ('clf', LogisticRegression(random_state=random_state, max_iter=1000, n_jobs=-1))
        ])
        
    def train(self, X_train: list, y_train: list) -> float:
        """Trains the baseline model and returns the training time."""
        print("Training Baseline Model (TF-IDF + Logistic Regression)...")
        start_time = time.time()
        self.model.fit(X_train, y_train)
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds.")
        return training_time
        
    def evaluate(self, X_test: list, y_test: list) -> Dict[str, Any]:
        """Evaluates the model and calculates latency metrics."""
        print("Evaluating Baseline Model...")
        # Measure accuracy
        accuracy = self.model.score(X_test, y_test)
        
        # Measure inference latency
        start_time = time.time()
        _ = self.model.predict(X_test[:1000]) # Benchmark on 1000 samples
        inference_time = time.time() - start_time
        
        latency_per_sample_ms = (inference_time / 1000) * 1000
        
        metrics = {
            "accuracy": accuracy,
            "latency_ms_per_sample": latency_per_sample_ms
        }
        return metrics
