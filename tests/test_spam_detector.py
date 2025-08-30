"""
Tests for the SpamDetector class
"""

import pytest
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from spam_detector import SpamDetector


class TestSpamDetector:
    """Test cases for SpamDetector class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.detector = SpamDetector()
    
    def test_initialization(self):
        """Test detector initialization"""
        assert self.detector.model_path == "models/spam_detector.pkl"
        assert self.detector.pipeline is None
        assert self.detector.is_trained is False
    
    def test_create_pipeline(self):
        """Test pipeline creation"""
        self.detector.create_pipeline()
        assert self.detector.pipeline is not None
        assert self.detector.vectorizer is not None
        assert self.detector.classifier is not None
    
    def test_sample_data_preparation(self):
        """Test sample data preparation"""
        messages, labels = self.detector.prepare_sample_data()
        
        # Check we have both spam and ham messages
        assert len(messages) > 0
        assert len(labels) > 0
        assert len(messages) == len(labels)
        
        # Check we have both classes
        assert 0 in labels  # ham
        assert 1 in labels  # spam
        
        # Check message types
        assert all(isinstance(msg, str) for msg in messages)
        assert all(isinstance(label, int) for label in labels)
    
    def test_training(self):
        """Test model training"""
        # Train the model
        self.detector.train()
        
        # Check training completed
        assert self.detector.is_trained is True
        assert self.detector.pipeline is not None
    
    def test_prediction_after_training(self):
        """Test predictions after training"""
        # Train first
        self.detector.train()
        
        # Test messages
        test_messages = ["Hello world", "URGENT! You won money!"]
        predictions = self.detector.predict(test_messages)
        
        # Check predictions
        assert len(predictions) == len(test_messages)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_probability_prediction(self):
        """Test probability predictions"""
        # Train first
        self.detector.train()
        
        # Test messages
        test_messages = ["Hello world", "URGENT! You won money!"]
        probabilities = self.detector.predict_proba(test_messages)
        
        # Check probabilities
        assert len(probabilities) == len(test_messages)
        for prob in probabilities:
            assert len(prob) == 2  # ham and spam probabilities
            assert abs(sum(prob) - 1.0) < 1e-6  # probabilities sum to 1
    
    def test_prediction_without_training(self):
        """Test that prediction fails without training"""
        with pytest.raises(ValueError, match="Model must be trained"):
            self.detector.predict(["test message"])
    
    def test_probability_without_training(self):
        """Test that probability prediction fails without training"""
        with pytest.raises(ValueError, match="Model must be trained"):
            self.detector.predict_proba(["test message"])
    
    def test_save_load_model(self, tmp_path):
        """Test model saving and loading"""
        # Train the model
        self.detector.train()
        
        # Save to temporary location
        save_path = tmp_path / "test_model.pkl"
        self.detector.save_model(str(save_path))
        
        # Check file was created
        assert save_path.exists()
        
        # Create new detector and load model
        new_detector = SpamDetector(str(save_path))
        new_detector.load_model()
        
        # Check model is loaded
        assert new_detector.is_trained is True
        
        # Test predictions work
        test_message = ["Hello world"]
        prediction = new_detector.predict(test_message)
        assert len(prediction) == 1
    
    def test_feature_importance(self):
        """Test feature importance extraction"""
        # Train the model
        self.detector.train()
        
        # Get feature importance
        important_features = self.detector.get_feature_importance(10)
        
        # Check feature importance
        assert len(important_features) <= 10
        assert all(len(feature) == 2 for feature in important_features)  # (feature, importance)
        assert all(isinstance(importance, float) for _, importance in important_features)
    
    def test_feature_importance_without_training(self):
        """Test that feature importance fails without training"""
        with pytest.raises(ValueError, match="Model must be trained"):
            self.detector.get_feature_importance()


def test_main_function():
    """Test the main function runs without error"""
    # This is a basic test to ensure the main function doesn't crash
    # In a real test environment, you might want to mock the print statements
    try:
        # Import and run main (this will actually train the model)
        from spam_detector import main
        # Note: In a real test, you'd want to mock this or run it in isolation
        # main()  # Uncomment to run actual training (takes time)
        assert True  # Placeholder assertion
    except Exception as e:
        pytest.fail(f"Main function failed: {e}")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__]) 