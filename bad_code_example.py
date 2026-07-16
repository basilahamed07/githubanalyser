# Bad Coding Practices Example

# 1. Global variables - poor practice
global_counter = 0
global_data = []

# 2. No type hints and poor naming
def calc(x, y, z):
    result = x + y * z
    return result

# 3. God function - does too many things
def process_data(data, mode, filter_type, output_format):
    # Read file
    with open('data.txt', 'r') as f:
        raw_data = f.read()
    
    # Parse data
    lines = raw_data.split('\n')
    parsed = []
    for line in lines:
        if line:
            parts = line.split(',')
            parsed.append(parts)
    
    # Filter data
    if filter_type == 1:
        filtered = [item for item in parsed if item[0] != 'skip']
    elif filter_type == 2:
        filtered = [item for item in parsed if len(item) > 2]
    else:
        filtered = parsed
    
    # Format output
    if output_format == 'json':
        import json
        return json.dumps(filtered)
    elif output_format == 'csv':
        return ','.join([str(item) for item in filtered])
    else:
        return str(filtered)

# 4. Bare except clause - catches everything
def dangerous_operation():
    try:
        result = 1 / 0
    except:
        print("Error occurred")

# 5. Mutable default argument - classic Python pitfall
def append_to_list(item, target=[]):
    target.append(item)
    return target

# 6. Hardcoded values and secrets
DB_PASSWORD = "admin123"
API_KEY = "sk_live_abcd1234efgh5678"
SECRET_URL = "https://internal.company.com/api/secret"

# 7. No error handling
def parse_json_file(filename):
    import json
    with open(filename) as f:
        data = json.load(f)
    return data[0]['nested']['value']

# 8. Code duplication
def validate_username(username):
    if len(username) < 3:
        return False
    if len(username) > 20:
        return False
    if not username.isalnum():
        return False
    return True

def validate_email(email):
    if len(email) < 3:
        return False
    if len(email) > 100:
        return False
    if '@' not in email:
        return False
    return True

# 9. No documentation
def xyz(a, b, c):
    return (a * b) + (c ** 2) - (a / b)

# 10. Magic numbers without explanation
def calculate_price(quantity, rate):
    if quantity > 100:
        discount = 0.15
    elif quantity > 50:
        discount = 0.10
    elif quantity > 10:
        discount = 0.05
    else:
        discount = 0
    
    return quantity * rate * (1 - discount) + 50 + 12.5

# 11. Poor resource management
def read_all_files(directory):
    import os
    results = []
    for file in os.listdir(directory):
        f = open(directory + '/' + file, 'r')
        results.append(f.read())
    # Files never closed!
    return results

# 12. Inconsistent naming conventions
myVar = 10
MY_CONSTANT = 20
_privateVar = 30

class BadClass:
    def __init__(self):
        self.someAttr = 1
        self.AnotherAttr = 2
    
    def DoSomething(self):
        pass
    
    def doSomethingElse(self):
        pass
