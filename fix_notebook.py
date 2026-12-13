#!/usr/bin/env python3
"""
Fix the Colab_Demo.ipynb notebook by properly parsing and reconstructing it.
The issue is that source arrays contain unquoted lines (Python code without JSON string quotes).
"""

import json
import re

def fix_notebook():
    with open('Colab_Demo_clean.ipynb', 'rb') as f:
        content = f.read().decode('utf-8', errors='replace')

    # The problem: some source arrays have lines like:
    #     "    for p in required_paths:\\n",
    # instead of:
    #     "    for p in required_paths:\\n",

    # Let's find all source arrays and fix them
    # Pattern: "source": [ ... lines ... ]

    # First, let's parse the JSON as best we can and fix the cells
    # We'll use a more robust approach - parse cell by cell

    # Find the start of cells array
    cells_start = content.find('"cells": [')
    if cells_start == -1:
        print("Could not find cells array")
        return

    # Let's manually parse the cells
    # We'll use a simpler approach: extract each cell and fix its source array

    # Use regex to find cell objects
    cell_pattern = re.compile(r'\{[^{}]*"cell_type"[^{}]*\{[^{}]*\}[^{}]*\}', re.DOTALL)

    # Better approach: Let's just load the whole thing with a custom decoder that handles the issue
    # The issue is that some lines in source arrays are not valid JSON strings

    # Let's do a more targeted fix:
    # Find all occurrences where a line in a source array doesn't start with a quote

    lines = content.split('\n')
    in_source = False
    source_indent = 0
    fixed_lines = []

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Detect entering a source array
        if '"source": [' in line:
            in_source = True
            source_indent = len(line) - len(line.lstrip())
            fixed_lines.append(line)
            continue

        # Detect exiting a source array
        if in_source and stripped == ']':
            in_source = False
            fixed_lines.append(line)
            continue

        if in_source:
            # Check if this line should be a JSON string but isn't properly quoted
            # A valid source line should start with whitespace then a quote
            if stripped and not stripped.startswith('"') and not stripped.startswith('"'):
                # This line needs to be quoted
                # Find the indentation
                indent = len(line) - len(line.lstrip())
                # The line should be a JSON string with proper escaping
                content_part = line.lstrip()
                # Escape backslashes and quotes
                content_part = content_part.replace('\\', '\\\\').replace('"', '\\"')
                # If it doesn't end with comma or newline escape, add \n
                if not content_part.endswith('\\n') and not content_part.endswith('\\n",'):
                    content_part = content_part + '\\n'
                # Add quotes
                fixed_line = ' ' * indent + '"' + content_part + '"'
                if i < len(lines) - 1 and not lines[i+1].strip().startswith(']'):
                    fixed_line += ','
                fixed_lines.append(fixed_line)
            else:
                fixed_lines.append(line)
        else:
            fixed_lines.append(line)

    fixed_content = '\n'.join(fixed_lines)

    # Try to parse
    try:
        data = json.loads(fixed_content)
        with open('Colab_Demo_fixed.ipynb', 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print("Fixed notebook saved!")
    except json.JSONDecodeError as e:
        print(f"Still invalid: {e.msg} at position {e.pos}")
        # Print context
        start = max(0, e.pos - 100)
        end = min(len(fixed_content), e.pos + 100)
        print(repr(fixed_content[start:end]))

if __name__ == '__main__':
    fix_notebook()