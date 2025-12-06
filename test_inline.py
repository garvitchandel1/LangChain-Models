# Minimal file to reproduce inline suggestions (Python)
# Open this file in VS Code, set language to Python, and type to see inline suggestions.

def greet(name):
    """Return a greeting for `name`."""
    return f"Hello, {name}"


# Try a larger function to encourage completions from Copilot
def calculate_total(prices: list[float]) -> float:
    """Calculate the sum of a list of prices and return the total."""
    total = 0.0
    for p in prices:
        total += p
    return total


# TODO: Implement a currency conversion helper that Copilot should suggest.
def convert_amount(amount: float, rate: float) -> float:
    
    
    pass
