#!/usr/bin/env python3
"""
Demo script for the Spam Detection ML System

This script demonstrates the local functionality of the spam detection system
before deploying to the cloud.
"""

import sys
import os
import time

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from spam_detector import SpamDetector


def print_header(title):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)


def print_section(title):
    """Print a formatted section header"""
    print(f"\n{'-'*40}")
    print(f" {title}")
    print("-"*40)


def demo_model_training():
    """Demonstrate model training"""
    print_section("Model Training")
    
    print("Initializing SpamDetector...")
    detector = SpamDetector()
    
    print("Training model with sample data...")
    start_time = time.time()
    detector.train()
    training_time = time.time() - start_time
    
    print(f"✅ Model trained successfully in {training_time:.2f} seconds")
    print(f"✅ Model saved to: {detector.model_path}")
    
    return detector


def demo_predictions(detector):
    """Demonstrate model predictions"""
    print_section("Making Predictions")
    
    # Test messages
    test_messages = [
        "Hi there, how are you doing?",
        "URGENT! You've won $1000000! Click here to claim!",
        "Can you send me the quarterly report?",
        "FREE VIAGRA NOW!!! Limited time offer!",
        "Meeting tomorrow at 3 PM in conference room A",
        "Make money fast! Work from home!",
        "Thanks for your help with the project",
        "Get rich quick! Double your money in 24 hours!",
        "The weather is beautiful today",
        "FREE iPhone 15! Just pay shipping!"
    ]
    
    print(f"Testing {len(test_messages)} messages...")
    
    # Get predictions
    predictions = detector.predict(test_messages)
    probabilities = detector.predict_proba(test_messages)
    
    # Display results
    print("\nPrediction Results:")
    print("-" * 80)
    print(f"{'Message':<50} {'Prediction':<10} {'Confidence':<12}")
    print("-" * 80)
    
    for i, (msg, pred, prob) in enumerate(zip(test_messages, predictions, probabilities)):
        prediction_label = "SPAM" if pred == 1 else "HAM"
        confidence = max(prob)
        confidence_pct = confidence * 100
        
        # Truncate long messages
        display_msg = msg[:47] + "..." if len(msg) > 50 else msg
        
        print(f"{display_msg:<50} {prediction_label:<10} {confidence_pct:>8.1f}%")
    
    # Summary statistics
    spam_count = sum(predictions)
    ham_count = len(predictions) - spam_count
    
    print("-" * 80)
    print(f"Summary: {ham_count} HAM messages, {spam_count} SPAM messages")


def demo_feature_importance(detector):
    """Demonstrate feature importance analysis"""
    print_section("Feature Importance Analysis")
    
    print("Extracting top 15 most important features...")
    important_features = detector.get_feature_importance(15)
    
    print("\nTop Features for Spam Detection:")
    print("-" * 50)
    print(f"{'Feature':<30} {'Importance':<15}")
    print("-" * 50)
    
    for feature, importance in important_features:
        print(f"{feature:<30} {importance:>12.4f}")
    
    print("-" * 50)


def demo_model_persistence(detector):
    """Demonstrate model saving and loading"""
    print_section("Model Persistence")
    
    # Save model
    print("Saving model...")
    detector.save_model()
    print("✅ Model saved successfully")
    
    # Create new detector and load model
    print("Creating new detector instance...")
    new_detector = SpamDetector()
    
    print("Loading saved model...")
    new_detector.load_model()
    print("✅ Model loaded successfully")
    
    # Test that it works
    test_message = ["Hello world"]
    prediction = new_detector.predict(test_message)
    print(f"✅ Test prediction successful: {prediction}")


def demo_api_endpoints():
    """Demonstrate API endpoints"""
    print_section("API Endpoints")
    
    print("The following API endpoints are available when running the Flask server:")
    print()
    
    endpoints = [
        ("GET  /health", "Health check and status"),
        ("POST /predict", "Batch message classification"),
        ("POST /predict/single", "Single message classification"),
        ("GET  /metrics", "API performance metrics"),
        ("GET  /model/info", "Model information and features"),
        ("POST /model/retrain", "Retrain the model")
    ]
    
    for endpoint, description in endpoints:
        print(f"  {endpoint:<20} - {description}")
    
    print("\nTo start the API server, run:")
    print("  python src/app.py")
    print("\nThen open frontend/index.html in your browser for the web interface.")


def main():
    """Main demo function"""
    print_header("AI/ML Spam Detection System - Local Demo")
    
    try:
        # Demo 1: Model Training
        detector = demo_model_training()
        
        # Demo 2: Predictions
        demo_predictions(detector)
        
        # Demo 3: Feature Importance
        demo_feature_importance(detector)
        
        # Demo 4: Model Persistence
        demo_model_persistence(detector)
        
        # Demo 5: API Endpoints
        demo_api_endpoints()
        
        print_header("Demo Completed Successfully! 🎉")
        print("\nNext steps:")
        print("1. Start the Flask API: python src/app.py")
        print("2. Open the web frontend: frontend/index.html")
        print("3. Deploy to AWS: ./scripts/deploy.sh dev")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {str(e)}")
        print("Please check that all dependencies are installed:")
        print("  pip install -r requirements.txt")
        sys.exit(1)


if __name__ == "__main__":
    main() 