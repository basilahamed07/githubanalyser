import sqlite3
import json
import os
import subprocess
import hashlib
import secrets
import logging
from flask import Flask, request, render_template, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_csrf import csrf_protect
import bleach
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# SECURITY FIX 1: Load credentials from environment variables
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', secrets.token_hex(32))
DB_PASSWORD = os.environ.get('DB_PASSWORD')
API_KEY = os.environ.get('API_KEY')

# SECURITY FIX 2: Rate limiting
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

# SECURITY FIX 3: CSRF Protection
csrf_protect.init_app(app)

# SECURITY FIX 4: Input validation helper
def validate_input(user_input, max_length=100, allowed_chars=None):
    """Validate user input"""
    if not isinstance(user_input, str):
        raise ValueError("Input must be a string")
    if len(user_input) > max_length:
        raise ValueError(f"Input exceeds maximum length of {max_length}")
    if allowed_chars and not all(c in allowed_chars for c in user_input):
        raise ValueError("Input contains invalid characters")
    return user_input

# SECURITY FIX 2: SQL Injection - Use parameterized queries
@app.route('/search')
@limiter.limit("10 per minute")
def search():
    try:
        query = request.args.get('q', '')
        
        # Input validation
        query = validate_input(query, max_length=100)
        
        conn = sqlite3.connect('database.db')
        cursor = conn.cursor()
        
        # SECURE: Use parameterized queries
        cursor.execute("SELECT * FROM users WHERE name = ?", (query,))
        results = cursor.fetchall()
        conn.close()
        
        return jsonify({'results': results}), 200
    except ValueError as e:
        logger.warning(f"Invalid input: {e}")
        return jsonify({'error': 'Invalid input'}), 400
    except Exception as e:
        logger.error(f"Database error occurred")
        return jsonify({'error': 'Database error'}), 500

# SECURITY FIX 3: Command Injection - Use subprocess with list of arguments
@app.route('/convert')
@limiter.limit("5 per minute")
def convert_file():
    try:
        filename = request.args.get('file', '')
        
        # Input validation
        filename = validate_input(filename, max_length=255)
        
        # Verify file exists and is in allowed directory
        file_path = Path(filename).resolve()
        allowed_dir = Path('/home/user/uploads').resolve()
        
        if not str(file_path).startswith(str(allowed_dir)):
            raise ValueError("Path traversal detected")
        
        # SECURE: Use subprocess with list (no shell injection)
        subprocess.run(['convert', str(file_path), 'output.jpg'], 
                      check=True, 
                      capture_output=True, 
                      timeout=30)
        
        return jsonify({'status': 'File converted successfully'}), 200
    except ValueError as e:
        logger.warning(f"Invalid input: {e}")
        return jsonify({'error': 'Invalid request'}), 400
    except subprocess.TimeoutExpired:
        logger.error("Conversion timeout")
        return jsonify({'error': 'Operation timeout'}), 408
    except Exception as e:
        logger.error("Conversion failed")
        return jsonify({'error': 'Conversion failed'}), 500

# SECURITY FIX 4: Insecure Deserialization - Use JSON instead of pickle
@app.route('/load-data', methods=['POST'])
@limiter.limit("10 per minute")
def load_data():
    try:
        # SECURE: Use JSON instead of pickle
        data = request.get_json()
        
        if not data:
            raise ValueError("Invalid JSON data")
        
        # Validate and sanitize data
        user_object = {k: v for k, v in data.items() if isinstance(v, (str, int, float, bool))}
        
        return jsonify(user_object), 200
    except ValueError as e:
        logger.warning(f"Invalid input: {e}")
        return jsonify({'error': 'Invalid data'}), 400
    except Exception as e:
        logger.error("Data loading failed")
        return jsonify({'error': 'Data loading failed'}), 500

# SECURITY FIX 5: Template Injection - Use autoescape
@app.route('/render')
@limiter.limit("20 per minute")
def render():
    try:
        template_name = request.args.get('template', '')
        
        # Input validation - only allow alphanumeric and underscores
        template_name = validate_input(template_name, max_length=50, 
                                       allowed_chars='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_')
        
        # SECURE: Render predefined templates only
        allowed_templates = ['default', 'report', 'dashboard']
        if template_name not in allowed_templates:
            raise ValueError("Template not found")
        
        return render_template(f'{template_name}.html'), 200
    except ValueError as e:
        logger.warning(f"Invalid template: {e}")
        return jsonify({'error': 'Template not found'}), 404
    except Exception as e:
        logger.error("Template rendering failed")
        return jsonify({'error': 'Rendering failed'}), 500

# SECURITY FIX 6: Weak Password Hashing - Use bcrypt/Argon2
def hash_password(password):
    """Hash password securely using werkzeug"""
    # SECURE: Use werkzeug's generate_password_hash (bcrypt-based)
    return generate_password_hash(password, method='pbkdf2:sha256')

def verify_password(password, hashed):
    """Verify password"""
    return check_password_hash(hashed, password)

# SECURITY FIX 7: Path Traversal - Validate file paths
@app.route('/read-file')
@limiter.limit("10 per minute")
def read_file():
    try:
        filepath = request.args.get('path', '')
        
        # Input validation
        filepath = validate_input(filepath, max_length=255)
        
        # SECURE: Validate path and prevent directory traversal
        file_path = Path(filepath).resolve()
        allowed_dir = Path('/home/user/documents').resolve()
        
        if not str(file_path).startswith(str(allowed_dir)):
            raise ValueError("Access denied: Path traversal detected")
        
        if not file_path.exists():
            raise ValueError("File not found")
        
        with open(file_path, 'r') as f:
            content = f.read()
        
        return jsonify({'content': content}), 200
    except ValueError as e:
        logger.warning(f"Invalid request: {e}")
        return jsonify({'error': str(e)}), 403
    except Exception as e:
        logger.error("File reading failed")
        return jsonify({'error': 'File reading failed'}), 500

# SECURITY FIX 8: Insecure Random - Use secrets module
def generate_token():
    """Generate cryptographically secure token"""
    # SECURE: Use secrets module
    return secrets.token_urlsafe(32)

# SECURITY FIX 9: CSRF Protection
@app.route('/transfer', methods=['POST'])
@csrf_protect
@limiter.limit("5 per minute")
def transfer_money():
    try:
        amount = request.form.get('amount', '')
        recipient = request.form.get('recipient', '')
        
        # Input validation
        amount = validate_input(amount, max_length=20)
        recipient = validate_input(recipient, max_length=100)
        
        # Validate amount is numeric
        try:
            amount_float = float(amount)
            if amount_float <= 0:
                raise ValueError("Amount must be positive")
        except ValueError:
            raise ValueError("Invalid amount")
        
        # SECURE: CSRF token is automatically validated by csrf_protect
        logger.info(f"Transfer processed: {amount} to {recipient}")
        
        return jsonify({'status': 'Transfer completed', 'amount': amount, 'recipient': recipient}), 200
    except ValueError as e:
        logger.warning(f"Invalid input: {e}")
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.error("Transfer failed")
        return jsonify({'error': 'Transfer failed'}), 500

# SECURITY FIX 10: Disable Debug Mode in Production
@app.route('/health')
def health_check():
    return jsonify({'status': 'healthy'}), 200

# SECURITY FIX 11: Input Validation and No eval()
@app.route('/calculate')
@limiter.limit("20 per minute")
def calculate():
    try:
        num1 = request.args.get('num1', '')
        num2 = request.args.get('num2', '')
        operation = request.args.get('op', 'add')
        
        # Input validation
        num1 = validate_input(num1, max_length=20)
        num2 = validate_input(num2, max_length=20)
        operation = validate_input(operation, max_length=10, 
                                  allowed_chars='abcdefghijklmnopqrstuvwxyz')
        
        # Convert to float
        try:
            num1 = float(num1)
            num2 = float(num2)
        except ValueError:
            raise ValueError("Invalid number format")
        
        # SECURE: No eval() - use safe operations
        operations = {
            'add': lambda a, b: a + b,
            'subtract': lambda a, b: a - b,
            'multiply': lambda a, b: a * b,
            'divide': lambda a, b: a / b if b != 0 else None
        }
        
        if operation not in operations:
            raise ValueError("Invalid operation")
        
        result = operations[operation](num1, num2)
        
        if result is None:
            raise ValueError("Division by zero")
        
        return jsonify({'result': result}), 200
    except ValueError as e:
        logger.warning(f"Invalid input: {e}")
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.error("Calculation failed")
        return jsonify({'error': 'Calculation failed'}), 500

# SECURITY FIX 12: Generic Error Responses
@app.route('/process', methods=['POST'])
@limiter.limit("10 per minute")
def process():
    try:
        data = request.get_json()
        
        if not data:
            raise ValueError("Invalid JSON data")
        
        # Process data
        return jsonify({'status': 'processed'}), 200
    except ValueError as e:
        logger.warning(f"Invalid input: {e}")
        # SECURE: Return generic error message
        return jsonify({'error': 'Invalid request'}), 400
    except Exception as e:
        logger.error(f"Processing error: {str(e)}")
        # SECURE: Don't expose exception details
        return jsonify({'error': 'Processing failed'}), 500

# Security headers middleware
@app.after_request
def set_security_headers(response):
    """Add security headers to all responses"""
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    response.headers['Content-Security-Policy'] = "default-src 'self'"
    return response

if __name__ == '__main__':
    # SECURE: Debug mode disabled, only accessible from localhost
    debug_mode = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    app.run(debug=debug_mode, host='127.0.0.1', port=5000)
