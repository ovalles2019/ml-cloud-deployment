"""
Spam Detection ML Model

This module provides a complete spam detection system using TF-IDF features
and a Random Forest classifier. It includes training, prediction, and model
persistence functionality.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import joblib
import logging
from typing import List, Tuple, Optional
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpamDetector:
    """
    A machine learning model for detecting spam messages.
    
    Uses TF-IDF features and Random Forest classifier for robust
    spam detection with high accuracy.
    """
    
    def __init__(self, model_path: str = "models/spam_detector.pkl"):
        """
        Initialize the SpamDetector.
        
        Args:
            model_path: Path to save/load the trained model
        """
        self.model_path = model_path
        self.pipeline = None
        self.vectorizer = None
        self.classifier = None
        self.is_trained = False
        
    def create_pipeline(self) -> None:
        """Create the ML pipeline with TF-IDF vectorizer and Random Forest classifier."""
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
        self.classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.pipeline = Pipeline([
            ('vectorizer', self.vectorizer),
            ('classifier', self.classifier)
        ])
        
        logger.info("ML pipeline created successfully")
    
    def prepare_sample_data(self) -> Tuple[List[str], List[int]]:
        """
        Create sample training data for demonstration.
        In production, you would load real data from your dataset.
        """
        # Sample spam and ham messages
        spam_messages = [
            "URGENT! You've won $1000000! Click here to claim!",
            "FREE VIAGRA NOW!!! Limited time offer!",
            "Make money fast! Work from home!",
            "CONGRATULATIONS! You're our 1,000,000th visitor!",
            "Get rich quick! Double your money in 24 hours!",
            "FREE iPhone 15! Just pay shipping!",
            "LOSE WEIGHT FAST! Miracle diet pills!",
            "EARN $5000 PER DAY! Join our program!",
            "FREE CREDIT REPORT! Check your score now!",
            "WIN A CAR! Enter our sweepstakes today!"
        ]
        
        ham_messages = [
            "Hi John, how are you doing?",
            "Meeting tomorrow at 3 PM in conference room A",
            "Please review the attached document",
            "Thanks for your help with the project",
            "Can you send me the quarterly report?",
            "Happy birthday! Hope you have a great day!",
            "The weather is beautiful today",
            "I'll be late for the meeting",
            "Please confirm your attendance",
            "Great job on the presentation yesterday"
        ]
        
        # Combine and label the data
        messages = spam_messages + ham_messages
        labels = [1] * len(spam_messages) + [0] * len(ham_messages)  # 1=spam, 0=ham
        
        return messages, labels
    
    def train(self, X: Optional[List[str]] = None, y: Optional[List[int]] = None) -> None:
        """
        Train the spam detection model.
        
        Args:
            X: List of text messages (optional, uses sample data if not provided)
            y: List of labels (optional, uses sample data if not provided)
        """
        if X is None or y is None:
            logger.info("Using sample data for training")
            X, y = self.prepare_sample_data()
        
        # Create pipeline if not already created
        if self.pipeline is None:
            self.create_pipeline()
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        logger.info(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples")
        
        # Train the model
        self.pipeline.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = self.pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        logger.info(f"Model training completed. Test accuracy: {accuracy:.4f}")
        logger.info("\nClassification Report:")
        logger.info(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
        
        # Cross-validation score
        cv_scores = cross_val_score(self.pipeline, X, y, cv=5)
        logger.info(f"Cross-validation scores: {cv_scores}")
        logger.info(f"Average CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        self.is_trained = True
        
    def predict(self, messages: List[str]) -> List[int]:
        """
        Predict whether messages are spam or ham.
        
        Args:
            messages: List of text messages to classify
            
        Returns:
            List of predictions (1=spam, 0=ham)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = self.pipeline.predict(messages)
        return predictions.tolist()
    
    def predict_proba(self, messages: List[str]) -> List[List[float]]:
        """
        Get probability scores for predictions.
        
        Args:
            messages: List of text messages to classify
            
        Returns:
            List of probability scores [ham_prob, spam_prob]
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        probabilities = self.pipeline.predict_proba(messages)
        return probabilities.tolist()
    
    def save_model(self, path: Optional[str] = None) -> None:
        """
        Save the trained model to disk.
        
        Args:
            path: Path to save the model (uses default if not provided)
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        save_path = path or self.model_path
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        joblib.dump(self.pipeline, save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, path: Optional[str] = None) -> None:
        """
        Load a trained model from disk.
        
        Args:
            path: Path to load the model from (uses default if not provided)
        """
        load_path = path or self.model_path
        
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Model file not found: {load_path}")
        
        self.pipeline = joblib.load(load_path)
        self.is_trained = True
        logger.info(f"Model loaded from {load_path}")
    
    def get_feature_importance(self, top_n: int = 20) -> List[Tuple[str, float]]:
        """
        Get the most important features for classification.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            List of (feature, importance) tuples
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        # Get feature names from vectorizer
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Get feature importance from classifier
        importance = self.classifier.feature_importances_
        
        # Sort by importance
        feature_importance = list(zip(feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        return feature_importance[:top_n]


def main():
    """Main function to demonstrate the SpamDetector usage."""
    # Initialize the detector
    detector = SpamDetector()
    
    # Train the model
    print("Training spam detection model...")
    detector.train()
    
    # Test predictions
    test_messages = [
        "Hi there, how are you?",
        "URGENT! You've won $5000! Click here!",
        "Can you send me the report?",
        "FREE MONEY! Double your investment!",
        "Meeting at 2 PM tomorrow"
    ]
    
    print("\nTesting predictions:")
    predictions = detector.predict(test_messages)
    probabilities = detector.predict_proba(test_messages)
    
    for i, (msg, pred, prob) in enumerate(zip(test_messages, predictions, probabilities)):
        label = "SPAM" if pred == 1 else "HAM"
        confidence = max(prob)
        print(f"{i+1}. {msg[:50]}... -> {label} (confidence: {confidence:.3f})")
    
    # Save the model
    detector.save_model()
    
    # Show feature importance
    print("\nTop 10 most important features:")
    important_features = detector.get_feature_importance(10)
    for feature, importance in important_features:
        print(f"  {feature}: {importance:.4f}")


if __name__ == "__main__":
    main() 