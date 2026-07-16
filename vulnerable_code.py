import sqlite3
import pickle
import os
from flask import Flask, request, render_template_string
import subprocess
import hashlib

app = Flask(__name__)

# VULNERABILITY 1: Hardcoded credentials
DB_PASSWORD = "admin123"
API_KEY = "sk-1234567890abcdef"
SECRET_TOKEN = "super_secret_key_12345"

# VULNERABILITY 2: SQL Injection
@app.route('/search')
def search():
    query = request.args.get('q')
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    # VULNERABLE: Direct string concatenation in SQL query
    cursor.execute("SELECT * FROM users WHERE name = '" + query + "'")
    results = cursor.fetchall()
    conn.close()
    return str(results)

# VULNERABILITY 3: Command Injection
@app.route('/convert')
def convert_file():
    filename = request.args.get('file')
    # VULNERABLE: User input directly in system command
    os.system(f"convert {filename} output.jpg")
    return "File converted"

# VULNERABILITY 4: Insecure Deserialization
@app.route('/load-data')
def load_data():
    data = request.args.get('data')
    # VULNERABLE: pickle.loads() with untrusted data
    user_object = pickle.loads(data)
    return str(user_object)

# VULNERABILITY 5: Template Injection
@app.route('/render')
def render():
    template = request.args.get('template')
    # VULNERABLE: render_template_string with user input
    return render_template_string(template)

# VULNERABILITY 6: Weak Password Hashing
def hash_password(password):
    # VULNERABLE: MD5 is not secure for password hashing
    return hashlib.md5(password.encode()).hexdigest()

# VULNERABILITY 7: Path Traversal
@app.route('/read-file')
def read_file():
    filepath = request.args.get('path')
    # VULNERABLE: No path validation
    with open(filepath, 'r') as f:
        return f.read()

# VULNERABILITY 8: Insecure Random
import random
def generate_token():
    # VULNERABLE: random module is not cryptographically secure
    return str(random.randint(1000000, 9999999))

# VULNERABILITY 9: No CSRF Protection
@app.route('/transfer', methods=['POST'])
def transfer_money():
    # VULNERABLE: No CSRF token validation
    amount = request.form.get('amount')
    recipient = request.form.get('recipient')
    # Process transfer without protection
    return f"Transferred {amount} to {recipient}"

# VULNERABILITY 10: Hardcoded Debug Mode
app.run(debug=True, host='0.0.0.0')

# VULNERABILITY 11: No Input Validation
@app.route('/calculate')
def calculate():
    num1 = request.args.get('num1')
    num2 = request.args.get('num2')
    # VULNERABLE: No type checking or validation
    result = eval(f"{num1} + {num2}")
    return str(result)

# VULNERABILITY 12: Exposed Exception Details
@app.route('/process')
def process():
    try:
        data = request.json
        # Some processing
        return data
    except Exception as e:
        # VULNERABLE: Exposing full exception details
        return str(e), 500
