# file: logging.py
# Utility script for log printing [extensible]

# import for type hinting
from __future__ import annotations


# Function (log) - print a log message with a level and colour
def log(message: str, level: str = 'INFO') -> None:
    colour = {'INFO': 34, 'WARNING': 33, 'ERROR': 31, 'OK': 32}[level]
    print(f'\033[1;{colour}m[{level}]\033[0m: {message}', flush = True)
