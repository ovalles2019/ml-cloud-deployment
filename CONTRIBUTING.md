# Contributing to AI Spam Detector

Thank you for your interest in contributing to the AI Spam Detector project! This document provides guidelines and information for contributors.

## 🤝 How to Contribute

### 1. Fork the Repository
- Fork the repository to your GitHub account
- Clone your fork locally: `git clone https://github.com/YOUR_USERNAME/ml-cloud-deployment.git`
- Add the upstream remote: `git remote add upstream https://github.com/ORIGINAL_OWNER/ml-cloud-deployment.git`

### 2. Create a Feature Branch
```bash
git checkout -b feature/your-feature-name
# or for bug fixes
git checkout -b fix/your-bug-description
```

### 3. Make Your Changes
- Follow the coding standards outlined below
- Write tests for new functionality
- Update documentation as needed
- Ensure all tests pass

### 4. Commit Your Changes
```bash
git add .
git commit -m "feat: add new feature description"
```

Use conventional commit messages:
- `feat:` for new features
- `fix:` for bug fixes
- `docs:` for documentation changes
- `style:` for formatting changes
- `refactor:` for code refactoring
- `test:` for adding tests
- `chore:` for maintenance tasks

### 5. Push and Create a Pull Request
```bash
git push origin feature/your-feature-name
```
Then create a Pull Request on GitHub with a clear description of your changes.

## 📋 Development Setup

### Prerequisites
- Python 3.8+
- Git
- AWS CLI (for deployment testing)

### Local Development
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/ml-cloud-deployment.git
cd ml-cloud-deployment

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run tests
python -m pytest tests/

# Start development server
python src/app.py
```

## 🧪 Testing

### Running Tests
```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest --cov=src tests/

# Run specific test file
python -m pytest tests/test_spam_detector.py

# Run with verbose output
python -m pytest -v tests/
```

### Writing Tests
- Place test files in the `tests/` directory
- Name test files with `test_` prefix
- Use descriptive test names
- Test both success and failure cases
- Mock external dependencies when appropriate

## 📝 Coding Standards

### Python Code Style
- Follow PEP 8 guidelines
- Use type hints for function parameters and return values
- Write docstrings for all functions and classes
- Keep functions focused and single-purpose
- Use meaningful variable and function names

### Example Code Structure
```python
def classify_message(message: str) -> Dict[str, Any]:
    """
    Classify a single message as spam or ham.
    
    Args:
        message: The text message to classify
        
    Returns:
        Dictionary containing classification results
        
    Raises:
        ValueError: If message is empty or invalid
    """
    if not message or not message.strip():
        raise ValueError("Message cannot be empty")
    
    # Your implementation here
    return result
```

### Frontend Code Style
- Use consistent indentation (2 spaces)
- Follow modern JavaScript/ES6+ practices
- Use meaningful variable and function names
- Comment complex logic
- Ensure responsive design

## 🏗️ Project Structure

```
ml-cloud-deployment/
├── src/                    # Source code
│   ├── spam_detector.py   # ML model implementation
│   └── app.py            # Flask API server
├── infrastructure/        # AWS infrastructure
│   ├── cloudformation.yaml # CloudFormation template
│   └── lambda_function.py # Lambda function code
├── frontend/             # Web interface
│   └── index.html        # Main frontend page
├── scripts/              # Deployment scripts
├── tests/                # Test files
├── requirements.txt      # Python dependencies
└── README.md            # Project documentation
```

## 🚀 Deployment

### Testing Deployment
```bash
# Test local functionality
python scripts/demo.py

# Deploy to AWS (requires AWS credentials)
./scripts/deploy.sh dev
```

### Environment Variables
Create a `.env` file based on `env.example`:
```bash
cp env.example .env
# Edit .env with your configuration
```

## 📊 Pull Request Guidelines

### Before Submitting
- [ ] Code follows project style guidelines
- [ ] Tests pass locally
- [ ] Documentation is updated
- [ ] No sensitive information is included
- [ ] Commit messages follow conventional format

### Pull Request Template
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Code refactoring
- [ ] Performance improvement

## Testing
- [ ] Local tests pass
- [ ] New tests added for new functionality
- [ ] Manual testing completed

## Screenshots (if applicable)
Add screenshots for UI changes

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] No breaking changes
```

## 🐛 Reporting Issues

### Bug Reports
When reporting bugs, please include:
- Clear description of the problem
- Steps to reproduce
- Expected vs. actual behavior
- Environment details (OS, Python version, etc.)
- Screenshots if applicable

### Feature Requests
For feature requests:
- Clear description of the feature
- Use case and benefits
- Mockups or examples if applicable

## 📚 Additional Resources

- [Python Style Guide (PEP 8)](https://www.python.org/dev/peps/pep-0008/)
- [Conventional Commits](https://www.conventionalcommits.org/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [AWS Documentation](https://docs.aws.amazon.com/)

## 🤝 Community Guidelines

- Be respectful and inclusive
- Help others learn and grow
- Provide constructive feedback
- Celebrate contributions and achievements
- Follow the project's code of conduct

## 📞 Getting Help

If you need help or have questions:
- Open an issue on GitHub
- Check existing issues and discussions
- Review the documentation
- Join community discussions

Thank you for contributing to making AI Spam Detector better! 🚀 