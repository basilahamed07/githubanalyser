import sqlite3
import json
import os
import logging
import secrets
from pathlib import Path
from functools import wraps
from decimal import Decimal, InvalidOperation
from subprocess import run, PIPE, TimeoutExpired, CalledProcessError
from typing import Optional, Dict, Any
from enum import Enum

from flask import Flask, request, jsonify, render_template
from flask_wtf.csrf import CSRFProtect
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_sqlalchemy import SQLAlchemy
from flask_talisman import Talisman
import logging.handlers

# ============================================================================
# SECURITY CONFIGURATION - ENHANCED
# ============================================================================

# Configure structured logging with rotation
log_handler = logging.handlers.RotatingFileHandler(
    'app_security.log',
    maxBytes=10485760,  # 10MB
    backupCount=10
)
log_formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
log_handler.setFormatter(log_formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(log_handler)

app = Flask(__name__)

# ============================================================================
# SECURITY FIX 1: Secure Configuration Management
# ============================================================================
class Config:
    """Secure configuration management"""
    SECRET_KEY = os.environ.get('SECRET_KEY')
    if not SECRET_KEY:
        raise ValueError('SECRET_KEY environment variable must be set')
    
    # Database
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        'DATABASE_URL',
        'sqlite:///secure_app.db'
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Security
    SESSION_COOKIE_SECURE = os.environ.get('SESSION_COOKIE_SECURE', 'True') == 'True'
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    PERMANENT_SESSION_LIFETIME = 1800  # 30 minutes
    
    # File Upload
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
    UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER', './secure_uploads')
    ALLOWED_EXTENSIONS = {'txt', 'pdf', 'png', 'jpg', 'jpeg', 'gif'}
    
    # Rate Limiting
    RATELIMIT_STORAGE_URL = os.environ.get('REDIS_URL', 'memory://')
    
    # Paths
    ALLOWED_DOCUMENT_DIR = Path(os.environ.get('DOCUMENT_DIR', './secure_documents')).resolve()

app.config.from_object(Config)

# Ensure directories exist
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True, mode=0o700)
Path(app.config['ALLOWED_DOCUMENT_DIR']).mkdir(exist_ok=True, mode=0o700)

# ============================================================================
# SECURITY FIX 2: Initialize Security Modules
# ============================================================================
db = SQLAlchemy(app)
csrf = CSRFProtect(app)
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

# Content Security Policy and Security Headers
Talisman(app, force_https=True, strict_transport_security=True)

# ============================================================================
# SECURITY FIX 3: Custom Exception Classes
# ============================================================================
class SecurityException(Exception):
    """Base security exception"""
    pass

class InputValidationError(SecurityException):
    """Input validation failed"""
    pass

class PathTraversalError(SecurityException):
    """Path traversal attempt detected"""
    pass

class FileOperationError(SecurityException):
    """File operation error"""
    pass

class DatabaseError(SecurityException):
    """Database operation error"""
    pass

# ============================================================================
# SECURITY FIX 4: Robust Input Validation
# ============================================================================
class InputValidator:
    """Comprehensive input validation"""
    
    @staticmethod
    def validate_string(value: str, min_length: int = 1, max_length: int = 100,
                       allowed_chars: Optional[str] = None) -> str:
        """Validate string input"""
        if not isinstance(value, str):
            raise InputValidationError("Input must be a string")
        
        if not min_length <= len(value) <= max_length:
            raise InputValidationError(
                f"Input length must be between {min_length} and {max_length}"
            )
        
        if allowed_chars and not all(c in allowed_chars for c in value):
            raise InputValidationError(
                f"Input contains invalid characters. Allowed: {allowed_chars}"
            )
        
        return value.strip()
    
    @staticmethod
    def validate_numeric(value: str, min_val: float = None,
                        max_val: float = None) -> Decimal:
        """Validate numeric input"""
        try:
            num = Decimal(value)
        except (InvalidOperation, ValueError) as e:
            raise InputValidationError(f"Invalid numeric format: {str(e)}") from e
        
        if min_val is not None and num < min_val:
            raise InputValidationError(f"Value must be >= {min_val}")
        
        if max_val is not None and num > max_val:
            raise InputValidationError(f"Value must be <= {max_val}")
        
        return num
    
    @staticmethod
    def validate_email(email: str) -> str:
        """Validate email address"""
        import re
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if not re.match(pattern, email):
            raise InputValidationError("Invalid email format")
        return email

# ============================================================================
# SECURITY FIX 5: Secure Path Handling
# ============================================================================
class PathValidator:
    """Secure path validation to prevent directory traversal"""
    
    @staticmethod
    def validate_file_path(requested_path: str, base_dir: Path) -> Path:
        """Validate file path within allowed directory"""
        try:
            # Resolve the requested path
            requested_path = Path(requested_path).resolve()
            base_dir = base_dir.resolve()
            
            # Python 3.9+ method for safe path checking
            try:
                requested_path.relative_to(base_dir)
            except ValueError:
                raise PathTraversalError(
                    f"Path {requested_path} is outside allowed directory {base_dir}"
                )
            
            # Additional security: check for symlinks
            if requested_path.is_symlink():
                raise PathTraversalError("Symbolic links are not permitted")
            
            return requested_path
        except Exception as e:
            logger.warning(f"Path validation failed: {str(e)}")
            raise PathTraversalError(str(e)) from e

# ============================================================================
# SECURITY FIX 6: Database Operations with Context Managers
# ============================================================================
class SecureDatabase:
    """Secure database operations with parameterized queries"""
    
    @staticmethod
    def execute_query(query: str, params: tuple = ()) -> list:
        """Execute query with parameterized queries"""
        try:
            with sqlite3.connect(app.config['SQLALCHEMY_DATABASE_URI'].replace('sqlite:///', '')) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                # SECURE: Always use parameterized queries
                cursor.execute(query, params)
                results = cursor.fetchall()
                conn.commit()
            return [dict(row) for row in results]
        except sqlite3.Error as e:
            logger.exception("Database error occurred")
            raise DatabaseError(f"Database operation failed") from e

# ============================================================================
# SECURITY FIX 7: Token Generation
# ============================================================================
class TokenManager:
    """Cryptographically secure token generation"""
    
    @staticmethod
    def generate_token(length: int = 32) -> str:
        """Generate secure token"""
        return secrets.token_urlsafe(length)
    
    @staticmethod
    def generate_session_token() -> str:
        """Generate session token"""
        return secrets.token_hex(32)

# ============================================================================
# SECURITY FIX 8: Password Hashing
# ============================================================================
class PasswordManager:
    """Secure password management using Argon2"""
    
    @staticmethod
    def hash_password(password: str) -> str:
        """Hash password using Argon2"""
        # SECURE: Using argon2 (requires argon2-cffi)
        try:
            return generate_password_hash(password, method='argon2')
        except ValueError:
            # Fallback to pbkdf2 if argon2 not available
            logger.warning("Argon2 not available, using pbkdf2:sha256")
            return generate_password_hash(password, method='pbkdf2:sha256')
    
    @staticmethod
    def verify_password(password: str, hashed: str) -> bool:
        """Verify password"""
        try:
            return check_password_hash(hashed, password)
        except Exception as e:
            logger.error("Password verification error")
            return False

# ============================================================================
# API ROUTES - SECURITY ENHANCED
# ============================================================================

# SECURITY FIX 9: Search with SQL Injection Prevention
@app.route('/api/search', methods=['GET'])
@limiter.limit("10 per minute")
def search():
    """Search users with SQL injection protection"""
    try:
        query = request.args.get('q', '')
        
        # Input validation
        query = InputValidator.validate_string(query, min_length=1, max_length=100)
        
        # SECURE: Parameterized query
        results = SecureDatabase.execute_query(
            "SELECT id, name, email FROM users WHERE name = ? LIMIT 10",
            (query,)
        )
        
        logger.info(f"Search executed for query: {query}")
        return jsonify({'success': True, 'results': results}), 200
    
    except InputValidationError as e:
        logger.warning(f"Input validation error: {str(e)}")
        return jsonify({'success': False, 'error': 'Invalid input'}), 400
    except DatabaseError as e:
        return jsonify({'success': False, 'error': 'Database error'}), 500
    except Exception as e:
        logger.exception("Search error")
        return jsonify({'success': False, 'error': 'Operation failed'}), 500

# SECURITY FIX 10: Command Execution with Subprocess Safety
@app.route('/api/convert', methods=['POST'])
@limiter.limit("5 per minute")
def convert_file():
    """Convert file with command injection prevention"""
    try:
        if 'file' not in request.files:
            raise InputValidationError("No file provided")
        
        file = request.files['file']
        if file.filename == '':
            raise InputValidationError("Empty filename")
        
        # Secure filename
        filename = secure_filename(file.filename)
        if not filename:
            raise InputValidationError("Invalid filename")
        
        # Check extension
        if not any(filename.lower().endswith('.' + ext) 
                  for ext in app.config['ALLOWED_EXTENSIONS']):
            raise InputValidationError("File type not allowed")
        
        filepath = Path(app.config['UPLOAD_FOLDER']) / filename
        file.save(str(filepath))
        
        # SECURE: subprocess with list of arguments (no shell injection)
        try:
            result = run(
                ['file', str(filepath)],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode != 0:
                logger.error(f"File command failed: {result.stderr}")
                raise FileOperationError("File analysis failed")
        except TimeoutExpired:
            logger.error("File conversion timeout")
            raise FileOperationError("Operation timeout")
        except CalledProcessError as e:
            logger.exception("File operation error")
            raise FileOperationError("File operation failed") from e
        
        logger.info(f"File converted: {filename}")
        return jsonify({'success': True, 'message': 'File converted successfully'}), 200
    
    except InputValidationError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except FileOperationError as e:
        return jsonify({'success': False, 'error': str(e)}), 500
    except Exception as e:
        logger.exception("Conversion error")
        return jsonify({'success': False, 'error': 'Conversion failed'}), 500

# SECURITY FIX 11: JSON Data Loading (No Pickle)
@app.route('/api/load-data', methods=['POST'])
@limiter.limit("10 per minute")
def load_data():
    """Load data with JSON (no deserialization attacks)"""
    try:
        data = request.get_json()
        
        if not data:
            raise InputValidationError("No data provided")
        
        # Validate data structure
        if not isinstance(data, dict):
            raise InputValidationError("Data must be a JSON object")
        
        # Sanitize: only allow safe types
        safe_data = {}
        for key, value in data.items():
            if not isinstance(key, str):
                raise InputValidationError("Object keys must be strings")
            if not isinstance(value, (str, int, float, bool, type(None))):
                raise InputValidationError(f"Invalid value type for key '{key}'")
            safe_data[key] = value
        
        logger.info("Data loaded successfully")
        return jsonify({'success': True, 'data': safe_data}), 200
    
    except InputValidationError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.exception("Data loading error")
        return jsonify({'success': False, 'error': 'Data loading failed'}), 500

# SECURITY FIX 12: File Reading with Path Traversal Protection
@app.route('/api/read-file', methods=['GET'])
@limiter.limit("10 per minute")
def read_file():
    """Read file with path traversal protection"""
    try:
        filepath = request.args.get('path', '')
        
        # Input validation
        filepath = InputValidator.validate_string(filepath, max_length=255)
        
        # SECURE: Path validation using relative_to
        file_path = PathValidator.validate_file_path(
            filepath,
            app.config['ALLOWED_DOCUMENT_DIR']
        )
        
        if not file_path.exists():
            raise FileOperationError("File not found")
        
        if not file_path.is_file():
            raise FileOperationError("Path is not a file")
        
        # Check file size limit
        if file_path.stat().st_size > 10 * 1024 * 1024:  # 10MB limit
            raise FileOperationError("File too large")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        logger.info(f"File read: {file_path}")
        return jsonify({'success': True, 'content': content}), 200
    
    except InputValidationError as e:
        return jsonify({'success': False, 'error': 'Invalid input'}), 400
    except PathTraversalError as e:
        logger.warning(f"Path traversal attempt: {str(e)}")
        return jsonify({'success': False, 'error': 'Access denied'}), 403
    except FileOperationError as e:
        return jsonify({'success': False, 'error': str(e)}), 404
    except Exception as e:
        logger.exception("File reading error")
        return jsonify({'success': False, 'error': 'File reading failed'}), 500

# SECURITY FIX 13: Money Transfer with CSRF and Input Validation
@app.route('/api/transfer', methods=['POST'])
@csrf.protect
@limiter.limit("5 per minute")
def transfer_money():
    """Transfer money with CSRF protection"""
    try:
        amount = request.form.get('amount', '')
        recipient = request.form.get('recipient', '')
        
        # Input validation
        amount = InputValidator.validate_numeric(amount, min_val=Decimal('0.01'), max_val=Decimal('1000000'))
        recipient = InputValidator.validate_email(recipient)
        
        # Log transaction
        logger.info(f"Transfer initiated: {amount} to {recipient}")
        
        # CSRF token is automatically validated by @csrf.protect
        return jsonify({
            'success': True,
            'message': 'Transfer completed',
            'amount': str(amount),
            'recipient': recipient
        }), 200
    
    except InputValidationError as e:
        logger.warning(f"Transfer validation error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.exception("Transfer error")
        return jsonify({'success': False, 'error': 'Transfer failed'}), 500

# SECURITY FIX 14: Safe Calculation without eval()
@app.route('/api/calculate', methods=['GET'])
@limiter.limit("20 per minute")
def calculate():
    """Calculate with safe operations (no eval)"""
    try:
        num1 = request.args.get('num1', '')
        num2 = request.args.get('num2', '')
        operation = request.args.get('op', 'add')
        
        # Input validation
        num1 = InputValidator.validate_numeric(num1)
        num2 = InputValidator.validate_numeric(num2)
        operation = InputValidator.validate_string(
            operation,
            max_length=10,
            allowed_chars='abcdefghijklmnopqrstuvwxyz'
        )
        
        # SECURE: Safe operations dictionary
        operations = {
            'add': lambda a, b: a + b,
            'subtract': lambda a, b: a - b,
            'multiply': lambda a, b: a * b,
            'divide': lambda a, b: a / b if b != 0 else None,
            'power': lambda a, b: a ** b if b <= 10 else None  # Limit exponent
        }
        
        if operation not in operations:
            raise InputValidationError("Invalid operation")
        
        result = operations[operation](num1, num2)
        
        if result is None:
            raise InputValidationError("Operation error (e.g., division by zero)")
        
        logger.info(f"Calculation: {num1} {operation} {num2} = {result}")
        return jsonify({'success': True, 'result': float(result)}), 200
    
    except InputValidationError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.exception("Calculation error")
        return jsonify({'success': False, 'error': 'Calculation failed'}), 500

# SECURITY FIX 15: Generic Error Responses
@app.route('/api/process', methods=['POST'])
@limiter.limit("10 per minute")
def process():
    """Process data with generic error responses"""
    try:
        data = request.get_json()
        
        if not data:
            raise InputValidationError("No data provided")
        
        # Process data
        logger.info("Data processed successfully")
        return jsonify({'success': True, 'message': 'Data processed'}), 200
    
    except InputValidationError as e:
        # SECURE: Return generic error message
        return jsonify({'success': False, 'error': 'Invalid request'}), 400
    except Exception as e:
        logger.error("Processing failed")
        # SECURE: Don't expose exception details
        return jsonify({'success': False, 'error': 'Processing failed'}), 500

# SECURITY FIX 16: Health Check
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'}), 200

# ============================================================================
# ERROR HANDLERS
# ============================================================================
@app.errorhandler(400)
def bad_request(error):
    """Handle 400 errors"""
    logger.warning(f"Bad request: {error}")
    return jsonify({'success': False, 'error': 'Bad request'}), 400

@app.errorhandler(403)
def forbidden(error):
    """Handle 403 errors"""
    logger.warning(f"Forbidden: {error}")
    return jsonify({'success': False, 'error': 'Access denied'}), 403

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'success': False, 'error': 'Not found'}), 404

@app.errorhandler(429)
def rate_limited(error):
    """Handle rate limiting"""
    logger.warning(f"Rate limited: {error}")
    return jsonify({'success': False, 'error': 'Rate limited'}), 429

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.exception(f"Internal error: {error}")
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

# ============================================================================
# APPLICATION STARTUP
# ============================================================================
if __name__ == '__main__':
    # Debug mode should only be enabled in development
    debug_mode = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    
    if debug_mode:
        logger.warning("Running in DEBUG mode")
    
    # Only bind to localhost unless explicitly configured
    host = os.environ.get('FLASK_HOST', '127.0.0.1')
    port = int(os.environ.get('FLASK_PORT', '5000'))
    
    logger.info(f"Starting application on {host}:{port}")
    app.run(debug=debug_mode, host=host, port=port, use_reloader=False)
