#!/bin/bash

# AI/ML Spam Detection Cloud Deployment Script
# This script automates the deployment process for the spam detection model

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
PROJECT_NAME="spam-detection-ml"
ENVIRONMENT=${1:-"dev"}
AWS_REGION=${AWS_REGION:-"us-east-1"}
STACK_NAME="${PROJECT_NAME}-${ENVIRONMENT}"

echo -e "${BLUE}🚀 Starting deployment for ${PROJECT_NAME} in ${ENVIRONMENT} environment${NC}"
echo -e "${BLUE}📍 AWS Region: ${AWS_REGION}${NC}"
echo -e "${BLUE}🏗️  Stack Name: ${STACK_NAME}${NC}"
echo ""

# Function to print colored output
print_status() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

# Check prerequisites
check_prerequisites() {
    echo -e "${BLUE}🔍 Checking prerequisites...${NC}"
    
    # Check if Python is installed
    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 is not installed"
        exit 1
    fi
    
    # Check if pip is installed
    if ! command -v pip3 &> /dev/null; then
        print_error "pip3 is not installed"
        exit 1
    fi
    
    # Check if AWS CLI is installed
    if ! command -v aws &> /dev/null; then
        print_error "AWS CLI is not installed"
        exit 1
    fi
    
    # Check if AWS credentials are configured
    if ! aws sts get-caller-identity &> /dev/null; then
        print_error "AWS credentials not configured. Run 'aws configure' first."
        exit 1
    fi
    
    print_status "All prerequisites are satisfied"
}

# Install Python dependencies
install_dependencies() {
    echo -e "${BLUE}📦 Installing Python dependencies...${NC}"
    
    cd "$(dirname "$0")/.."
    
    # Create virtual environment if it doesn't exist
    if [ ! -d "venv" ]; then
        print_status "Creating virtual environment..."
        python3 -m venv venv
    fi
    
    # Activate virtual environment
    source venv/bin/activate
    
    # Upgrade pip
    pip install --upgrade pip
    
    # Install requirements
    pip install -r requirements.txt
    
    print_status "Dependencies installed successfully"
}

# Train and save the ML model
train_model() {
    echo -e "${BLUE}🤖 Training ML model...${NC}"
    
    cd "$(dirname "$0")/.."
    source venv/bin/activate
    
    # Create models directory if it doesn't exist
    mkdir -p models
    
    # Train the model
    python src/spam_detector.py
    
    if [ -f "models/spam_detector.pkl" ]; then
        print_status "Model trained and saved successfully"
    else
        print_error "Model training failed"
        exit 1
    fi
}

# Create Lambda deployment package
create_lambda_package() {
    echo -e "${BLUE}📦 Creating Lambda deployment package...${NC}"
    
    cd "$(dirname "$0")/.."
    
    # Create deployment directory
    rm -rf deployment
    mkdir -p deployment
    
    # Copy Lambda function
    cp infrastructure/lambda_function.py deployment/
    
    # Install dependencies for Lambda (only what's needed)
    cd deployment
    source ../venv/bin/activate
    
    # Install only the necessary packages for Lambda
    pip install --target . boto3 joblib scikit-learn
    
    # Create ZIP file
    zip -r lambda_deployment.zip . -x "*.pyc" "__pycache__/*" "*.pyo" "*.pyd"
    
    cd ..
    
    if [ -f "deployment/lambda_deployment.zip" ]; then
        print_status "Lambda deployment package created successfully"
    else
        print_error "Failed to create Lambda deployment package"
        exit 1
    fi
}

# Deploy to AWS
deploy_to_aws() {
    echo -e "${BLUE}☁️  Deploying to AWS...${NC}"
    
    cd "$(dirname "$0")/.."
    
    # Upload model to S3 (if bucket exists)
    if aws s3 ls "s3://${PROJECT_NAME}-${ENVIRONMENT}-$(aws sts get-caller-identity --query Account --output text)" &> /dev/null; then
        print_status "Uploading model to S3..."
        aws s3 cp models/spam_detector.pkl "s3://${PROJECT_NAME}-${ENVIRONMENT}-$(aws sts get-caller-identity --query Account --output text)/models/"
    else
        print_warning "S3 bucket doesn't exist yet. It will be created by CloudFormation."
    fi
    
    # Deploy CloudFormation stack
    print_status "Deploying CloudFormation stack..."
    
    aws cloudformation deploy \
        --template-file infrastructure/cloudformation.yaml \
        --stack-name "$STACK_NAME" \
        --parameter-overrides \
            Environment="$ENVIRONMENT" \
            ModelBucketName="$PROJECT_NAME" \
        --capabilities CAPABILITY_NAMED_IAM \
        --region "$AWS_REGION"
    
    if [ $? -eq 0 ]; then
        print_status "CloudFormation stack deployed successfully"
    else
        print_error "CloudFormation deployment failed"
        exit 1
    fi
}

# Get deployment outputs
get_outputs() {
    echo -e "${BLUE}📊 Getting deployment outputs...${NC}"
    
    # Get stack outputs
    API_URL=$(aws cloudformation describe-stacks \
        --stack-name "$STACK_NAME" \
        --region "$AWS_REGION" \
        --query 'Stacks[0].Outputs[?OutputKey==`ApiGatewayUrl`].OutputValue' \
        --output text)
    
    MODEL_BUCKET=$(aws cloudformation describe-stacks \
        --stack-name "$STACK_NAME" \
        --region "$AWS_REGION" \
        --query 'Stacks[0].Outputs[?OutputKey==`ModelBucketName`].OutputValue' \
        --output text)
    
    DASHBOARD=$(aws cloudformation describe-stacks \
        --stack-name "$STACK_NAME" \
        --region "$AWS_REGION" \
        --query 'Stacks[0].Outputs[?OutputKey==`CloudWatchDashboardName`].OutputValue' \
        --output text)
    
    echo ""
    echo -e "${GREEN}🎉 Deployment completed successfully!${NC}"
    echo ""
    echo -e "${BLUE}📋 Deployment Summary:${NC}"
    echo -e "   Environment: ${ENVIRONMENT}"
    echo -e "   Stack Name: ${STACK_NAME}"
    echo -e "   API Gateway URL: ${API_URL}"
    echo -e "   Model S3 Bucket: ${MODEL_BUCKET}"
    echo -e "   CloudWatch Dashboard: ${DASHBOARD}"
    echo ""
    echo -e "${BLUE}🧪 Testing the API:${NC}"
    echo -e "   curl -X POST ${API_URL} \\"
    echo -e "     -H 'Content-Type: application/json' \\"
    echo -e "     -d '{\"messages\": [\"Hello world\", \"URGENT! You won money!\"]}'"
    echo ""
    echo -e "${BLUE}📊 Monitoring:${NC}"
    echo -e "   CloudWatch Dashboard: https://${AWS_REGION}.console.aws.amazon.com/cloudwatch/home?region=${AWS_REGION}#dashboards:name=${DASHBOARD}"
}

# Main deployment flow
main() {
    echo -e "${BLUE}🚀 Starting deployment process...${NC}"
    echo ""
    
    check_prerequisites
    install_dependencies
    train_model
    create_lambda_package
    deploy_to_aws
    get_outputs
    
    echo -e "${GREEN}🎉 All done! Your ML model is now deployed on AWS.${NC}"
}

# Run main function
main "$@" 