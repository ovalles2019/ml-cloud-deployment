"""
Flask API Server for Spam Detection

This module provides a REST API for the spam detection model,
including prediction endpoints, health checks, and monitoring.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
import time
import os
import sys
from datetime import datetime
import json

# Add src directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from spam_detector import SpamDetector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables
model = None
model_loaded = False
request_count = 0
error_count = 0
start_time = time.time()

# Configuration
MODEL_PATH = os.getenv('MODEL_PATH', 'models/spam_detector.pkl')
PORT = int(os.getenv('PORT', 5000))
DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'


def load_model():
    """Load the trained spam detection model."""
    global model, model_loaded
    
    try:
        model = SpamDetector(MODEL_PATH)
        
        # Check if model file exists, if not train a new one
        if not os.path.exists(MODEL_PATH):
            logger.info("Model file not found. Training new model...")
            model.train()
            model.save_model()
        else:
            logger.info("Loading existing model...")
            model.load_model()
        
        model_loaded = True
        logger.info("Model loaded successfully")
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        model_loaded = False


# Initialize model on startup (Flask 3.0+ compatibility)
with app.app_context():
    load_model()


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    global model_loaded
    
    status = {
        'status': 'healthy' if model_loaded else 'unhealthy',
        'timestamp': datetime.utcnow().isoformat(),
        'model_loaded': model_loaded,
        'uptime': time.time() - start_time
    }
    
    status_code = 200 if model_loaded else 503
    return jsonify(status), status_code


@app.route('/predict', methods=['POST'])
def predict():
    """Predict endpoint for spam detection."""
    global request_count, error_count
    
    request_count += 1
    start_time_request = time.time()
    
    try:
        # Get request data
        data = request.get_json()
        
        if not data or 'messages' not in data:
            error_count += 1
            return jsonify({
                'error': 'Missing "messages" field in request body',
                'example': {
                    'messages': ['Hello world', 'URGENT! You won money!']
                }
            }), 400
        
        messages = data['messages']
        
        if not isinstance(messages, list) or len(messages) == 0:
            error_count += 1
            return jsonify({
                'error': 'Messages must be a non-empty list of strings'
            }), 400
        
        # Validate message format
        for i, msg in enumerate(messages):
            if not isinstance(msg, str):
                error_count += 1
                return jsonify({
                    'error': f'Message at index {i} must be a string'
                }), 400
        
        # Make predictions
        predictions = model.predict(messages)
        probabilities = model.predict_proba(messages)
        
        # Calculate processing time
        processing_time = time.time() - start_time_request
        
        # Prepare response
        results = []
        for i, (msg, pred, prob) in enumerate(zip(messages, predictions, probabilities)):
            results.append({
                'message': msg,
                'prediction': 'spam' if pred == 1 else 'ham',
                'confidence': max(prob),
                'probabilities': {
                    'ham': prob[0],
                    'spam': prob[1]
                }
            })
        
        response = {
            'predictions': results,
            'processing_time': processing_time,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        logger.info(f"Prediction request processed successfully. Time: {processing_time:.4f}s")
        return jsonify(response), 200
        
    except Exception as e:
        error_count += 1
        logger.error(f"Error processing prediction request: {str(e)}")
        return jsonify({
            'error': 'Internal server error',
            'message': str(e)
        }), 500


@app.route('/predict/single', methods=['POST'])
def predict_single():
    """Single message prediction endpoint."""
    global request_count, error_count
    
    request_count += 1
    start_time_request = time.time()
    
    try:
        # Get request data
        data = request.get_json()
        
        if not data or 'message' not in data:
            error_count += 1
            return jsonify({
                'error': 'Missing "message" field in request body',
                'example': {
                    'message': 'Hello world'
                }
            }), 400
        
        message = data['message']
        
        if not isinstance(message, str):
            error_count += 1
            return jsonify({
                'error': 'Message must be a string'
            }), 400
        
        # Make prediction
        prediction = model.predict([message])[0]
        probability = model.predict_proba([message])[0]
        
        # Calculate processing time
        processing_time = time.time() - start_time_request
        
        response = {
            'message': message,
            'prediction': 'spam' if prediction == 1 else 'ham',
            'confidence': max(probability),
            'probabilities': {
                'ham': probability[0],
                'spam': probability[1]
            },
            'processing_time': processing_time,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        logger.info(f"Single prediction processed successfully. Time: {processing_time:.4f}s")
        return jsonify(response), 200
        
    except Exception as e:
        error_count += 1
        logger.error(f"Error processing single prediction: {str(e)}")
        return jsonify({
            'error': 'Internal server error',
            'message': str(e)
        }), 500


@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Get API metrics and statistics."""
    global request_count, error_count, start_time
    
    uptime = time.time() - start_time
    success_rate = ((request_count - error_count) / request_count * 100) if request_count > 0 else 0
    
    metrics = {
        'total_requests': request_count,
        'successful_requests': request_count - error_count,
        'error_requests': error_count,
        'success_rate': round(success_rate, 2),
        'uptime_seconds': round(uptime, 2),
        'uptime_formatted': f"{int(uptime // 3600)}h {int((uptime % 3600) // 60)}m {int(uptime % 60)}s",
        'timestamp': datetime.utcnow().isoformat()
    }
    
    return jsonify(metrics), 200


@app.route('/model/info', methods=['GET'])
def model_info():
    """Get information about the loaded model."""
    if not model_loaded:
        return jsonify({
            'error': 'Model not loaded'
        }), 503
    
    try:
        # Get feature importance
        important_features = model.get_feature_importance(10)
        
        info = {
            'model_type': 'Random Forest + TF-IDF',
            'model_path': MODEL_PATH,
            'is_trained': model.is_trained,
            'top_features': [
                {'feature': feature, 'importance': round(importance, 4)}
                for feature, importance in important_features
            ],
            'timestamp': datetime.utcnow().isoformat()
        }
        
        return jsonify(info), 200
        
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        return jsonify({
            'error': 'Error retrieving model information',
            'message': str(e)
        }), 500


@app.route('/model/retrain', methods=['POST'])
def retrain_model():
    """Retrain the model with new data."""
    global model, model_loaded
    
    try:
        # Get training data from request (optional)
        data = request.get_json() or {}
        X = data.get('messages', None)
        y = data.get('labels', None)
        
        # Retrain the model
        model.train(X, y)
        model.save_model()
        
        response = {
            'message': 'Model retrained successfully',
            'timestamp': datetime.utcnow().isoformat()
        }
        
        logger.info("Model retrained successfully")
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Error retraining model: {str(e)}")
        return jsonify({
            'error': 'Error retraining model',
            'message': str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        'error': 'Endpoint not found',
        'available_endpoints': [
            'GET /health',
            'POST /predict',
            'POST /predict/single',
            'GET /metrics',
            'GET /model/info',
            'POST /model/retrain'
        ]
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    global error_count
    error_count += 1
    
    return jsonify({
        'error': 'Internal server error',
        'message': 'Something went wrong on our end'
    }), 500


if __name__ == '__main__':
    # Load model before starting server
    load_model()
    
    if not model_loaded:
        logger.error("Failed to load model. Exiting.")
        sys.exit(1)
    
    logger.info(f"Starting Flask server on port {PORT}")
    logger.info(f"Debug mode: {DEBUG}")
    
    app.run(
        host='0.0.0.0',
        port=PORT,
        debug=DEBUG
    ) 