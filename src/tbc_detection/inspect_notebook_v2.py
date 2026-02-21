import json
import os

def inspect_notebook(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        
        output_lines = []
        output_lines.append(f"Notebook: {filepath}")
        
        cells = nb.get('cells', [])
        output_lines.append(f"Total cells: {len(cells)}\n")
        
        for i, cell in enumerate(cells):
            cell_type = cell.get('cell_type', 'unknown')
            source = cell.get('source', [])
            if isinstance(source, str):
                source = source.splitlines(keepends=True)
            
            output_lines.append(f"--- Cell {i} ({cell_type}) ---")
            if cell_type == 'markdown':
                output_lines.append("".join(source).strip())
            elif cell_type == 'code':
                # Join all source lines
                code_content = "".join(source).strip()
                output_lines.append(code_content)
            output_lines.append("\n")
            
        with open("notebook_analysis.txt", "w", encoding='utf-8') as f:
            f.write("\n".join(output_lines))
            
        print("Analysis written to notebook_analysis.txt")

    except Exception as e:
        print(f"Error reading notebook: {e}")

if __name__ == "__main__":
    inspect_notebook("3SCA_SK4_Y7_ep110.ipynb")
