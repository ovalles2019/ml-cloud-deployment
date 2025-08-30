"""
AWS Lambda Function for Spam Detection ML Model

This module provides serverless inference for the spam detection model
deployed on AWS Lambda with API Gateway integration.
"""

import json
import boto3
import os
import tempfile
import joblib
import logging
import time
from typing import Dict, List, Any
from datetime import datetime

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Global variables
model = None
model_loaded_time = None
model_bucket = os.environ.get('MODEL_BUCKET', 'spam-detection-models')
model_key = os.environ.get('MODEL_KEY', 'models/spam_detector.pkl')
environment = os.environ.get('ENVIRONMENT', 'dev')

# Initialize S3 client
s3_client = boto3.client('s3')
cloudwatch_client = boto3.client('cloudwatch')


def load_model() -> Any:
    """
    Load the ML model from S3.
    
    Returns:
        Loaded ML model pipeline
    """
    global model, model_loaded_time
    
    try:
        # Check if model is already loaded and not expired
        if model is not None and model_loaded_time is not None:
            # Reload model every hour to ensure freshness
            if time.time() - model_loaded_time < 3600:
                return model
        
        logger.info(f"Loading model from s3://{model_bucket}/{model_key}")
        
        # Download model from S3
        with tempfile.NamedTemporaryFile() as tmp_file:
            s3_client.download_file(model_bucket, model_key, tmp_file.name)
            model = joblib.load(tmp_file.name)
            model_loaded_time = time.time()
        
        logger.info("Model loaded successfully")
        return model
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise


def validate_input(event: Dict[str, Any]) -> tuple[List[str], Dict[str, Any]]:
    """
    Validate and parse the input event.
    
    Args:
        event: Lambda event
        
    Returns:
        Tuple of (messages, validation_errors)
    """
    try:
        body = event.get('body', '{}')
        if isinstance(body, str):
            body = json.loads(body)
        
        messages = body.get('messages', [])
        
        if not messages:
            return [], {'error': 'No messages provided', 'code': 'MISSING_MESSAGES'}
        
        if not isinstance(messages, list):
            return [], {'error': 'Messages must be a list', 'code': 'INVALID_MESSAGES_TYPE'}
        
        if len(messages) == 0:
            return [], {'error': 'Messages list cannot be empty', 'code': 'EMPTY_MESSAGES'}
        
        # Validate each message
        for i, msg in enumerate(messages):
            if not isinstance(msg, str):
                return [], {
                    'error': f'Message at index {i} must be a string',
                    'code': 'INVALID_MESSAGE_TYPE'
                }
            if len(msg.strip()) == 0:
                return [], {
                    'error': f'Message at index {i} cannot be empty',
                    'code': 'EMPTY_MESSAGE'
                }
        
        return messages, {}
        
    except json.JSONDecodeError:
        return [], {'error': 'Invalid JSON in request body', 'code': 'INVALID_JSON'}
    except Exception as e:
        return [], {'error': f'Error parsing request: {str(e)}', 'code': 'PARSE_ERROR'}


def make_predictions(messages: List[str]) -> List[Dict[str, Any]]:
    """
    Make predictions using the loaded model.
    
    Args:
        messages: List of text messages to classify
        
    Returns:
        List of prediction results
    """
    try:
        model = load_model()
        
        # Make predictions
        predictions = model.predict(messages)
        probabilities = model.predict_proba(messages)
        
        # Format results
        results = []
        for msg, pred, prob in zip(messages, predictions, probabilities):
            results.append({
                'message': msg,
                'prediction': 'spam' if pred == 1 else 'ham',
                'confidence': float(max(prob)),
                'probabilities': {
                    'ham': float(prob[0]),
                    'spam': float(prob[1])
                }
            })
        
        return results
        
    except Exception as e:
        logger.error(f"Error making predictions: {str(e)}")
        raise


def send_metrics(metric_name: str, value: float, unit: str = 'Count') -> None:
    """
    Send custom metrics to CloudWatch.
    
    Args:
        metric_name: Name of the metric
        value: Metric value
        unit: Metric unit
    """
    try:
        cloudwatch_client.put_metric_data(
            Namespace='SpamDetector',
            MetricData=[
                {
                    'MetricName': metric_name,
                    'Value': value,
                    'Unit': unit,
                    'Dimensions': [
                        {
                            'Name': 'Environment',
                            'Value': environment
                        },
                        {
                            'Name': 'Function',
                            'Value': 'spam-detector'
                        }
                    ]
                }
            ]
        )
    except Exception as e:
        logger.warning(f"Failed to send metric {metric_name}: {str(e)}")


def create_response(status_code: int, body: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a standardized API response.
    
    Args:
        status_code: HTTP status code
        body: Response body
        
    Returns:
        Formatted response
    """
    return {
        'statusCode': status_code,
        'headers': {
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Headers': 'Content-Type',
            'Access-Control-Allow-Methods': 'POST, OPTIONS'
        },
        'body': json.dumps(body, default=str)
    }


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    Main Lambda handler function.
    
    Args:
        event: Lambda event
        context: Lambda context
        
    Returns:
        API Gateway response
    """
    start_time = time.time()
    
    try:
        # Handle OPTIONS request for CORS
        if event.get('httpMethod') == 'OPTIONS':
            return create_response(200, {'message': 'OK'})
        
        # Validate input
        messages, validation_error = validate_input(event)
        if validation_error:
            send_metrics('ValidationErrors', 1)
            return create_response(400, validation_error)
        
        # Make predictions
        results = make_predictions(messages)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Send metrics
        send_metrics('InferenceTime', processing_time, 'Seconds')
        send_metrics('MessagesProcessed', len(messages))
        send_metrics('SuccessfulRequests', 1)
        
        # Create response
        response_body = {
            'predictions': results,
            'processing_time': processing_time,
            'timestamp': datetime.utcnow().isoformat(),
            'model_version': model_loaded_time,
            'environment': environment
        }
        
        logger.info(f"Successfully processed {len(messages)} messages in {processing_time:.4f}s")
        return create_response(200, response_body)
        
    except Exception as e:
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Send error metrics
        send_metrics('Errors', 1)
        send_metrics('FailedRequests', 1)
        
        logger.error(f"Error processing request: {str(e)}")
        
        error_response = {
            'error': 'Internal server error',
            'message': str(e),
            'processing_time': processing_time,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        return create_response(500, error_response)


def health_check(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    Health check endpoint for the Lambda function.
    
    Args:
        event: Lambda event
        context: Lambda context
        
    Returns:
        Health status response
    """
    try:
        # Try to load the model
        model = load_model()
        
        health_status = {
            'status': 'healthy',
            'timestamp': datetime.utcnow().isoformat(),
            'environment': environment,
            'model_loaded': model is not None,
            'model_bucket': model_bucket,
            'model_key': model_key
        }
        
        return create_response(200, health_status)
        
    except Exception as e:
        health_status = {
            'status': 'unhealthy',
            'timestamp': datetime.utcnow().isoformat(),
            'environment': environment,
            'error': str(e)
        }
        
        return create_response(503, health_status) 