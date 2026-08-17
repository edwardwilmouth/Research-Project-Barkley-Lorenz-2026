import json

# Open the notebook with utf-8 encoding
with open('Week3.ipynb', 'r', encoding='utf-8') as file:
    notebook_content = file.read()

# Parse the JSON content of the notebook
notebook_data = json.loads(notebook_content)

# Extract imports from code cells
imports = []
for cell in notebook_data['cells']:
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        imports += [line for line in source.split('\n') if line.strip().startswith('import') or line.strip().startswith('from')]

# Extract the unique imports
unique_imports = set(imports)

# Display the unique imports
for imp in unique_imports:
    print(imp)