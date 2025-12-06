import re
import pandas as pd

class FluentOutputParser:
    def __init__(self):
        self.headers = []
        self.data = []
        self.current_data = {}
        # Regex for header:  iter  continuity  x-velocity ...
        # Looks for "iter" and subsequent words
        self.header_pattern = re.compile(r"^\s*iter\s+([a-zA-Z0-9\-_]+(?:\s+[a-zA-Z0-9\-_]+)*)\s*$")
        
        # Regex for data:    123  1.2345e-03  ...
        # Integers starting line, followed by scientific notation or floats
        self.data_pattern = re.compile(r"^\s*(\d+)\s+([0-9\.eE\-\+]+(?:\s+[0-9\.eE\-\+]+)*)\s*$")

    def parse_line(self, line):
        """
        Parses a single line of output.
        Returns a dict of {column: value} if data found, else None.
        """
        line = line.strip()
        if not line:
            return None

        # Check for Header
        # Example: "  iter  continuity  x-velocity  y-velocity  k  omega "
        # We check if it starts with 'iter'
        if line.startswith("iter") and "continuity" in line:
            parts = line.split()
            # Standardize headers: ['iter', 'continuity', 'x-velocity', ...]
            self.headers = parts
            return None

        # Check for Data
        # Example: "    12  1.4563e-02  3.4322e-04 ..."
        # Must match data pattern and we must have headers
        match = self.data_pattern.match(line)
        if match and self.headers:
            iteration = int(match.group(1))
            values_str = match.group(2).split()
            
            # Ensure we have enough headers (excluding 'iter' which is group 1)
            # The values_str corresponds to headers[1:]
            if len(values_str) == len(self.headers) - 1:
                row = {'iter': iteration}
                try:
                    for i, val_str in enumerate(values_str):
                        header = self.headers[i+1]
                        row[header] = float(val_str)
                    
                    self.data.append(row)
                    return row
                except ValueError:
                    return None # Failed to parse float
        
        return None
