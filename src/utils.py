"""
Utility Functions Module
========================
Common utilities for file I/O, directory management, and configuration handling.
"""

import os
import json
import pickle
from pathlib import Path
from typing import Dict, Any
from datetime import datetime


def create_output_directories():
    """Create necessary output directories if they don't exist."""
    directories = [
        'output',
        'model',
        'data',
        'logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print(f"✅ Output directories created/verified")


def save_configuration(config: Dict[str, Any], filepath: str):
    """
    Save configuration dictionary to JSON file.
    
    Args:
        config: Configuration dictionary
        filepath: Path to save JSON file
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ Configuration saved to: {filepath}")


def load_configuration(filepath: str) -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Configuration dictionary
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    print(f"✅ Configuration loaded from: {filepath}")
    return config


def save_pickle(obj: Any, filepath: str):
    """
    Save Python object using pickle.
    
    Args:
        obj: Object to save
        filepath: Path to save pickle file
    """
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)


def load_pickle(filepath: str) -> Any:
    """
    Load Python object from pickle file.
    
    Args:
        filepath: Path to pickle file
        
    Returns:
        Loaded object
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def log_message(message: str, log_file: str = 'logs/pipeline.log'):
    """
    Log a message with timestamp.
    
    Args:
        message: Message to log
        log_file: Path to log file
    """
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_entry = f"[{timestamp}] {message}\n"
    
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(log_entry)


def format_currency(amount: float, currency: str = 'INR') -> str:
    """
    Format currency amount with commas and symbol.
    
    Args:
        amount: Amount to format
        currency: Currency code (INR, EUR, USD)
        
    Returns:
        Formatted string
    """
    symbols = {
        'INR': '₹',
        'EUR': '€',
        'USD': '$'
    }
    
    symbol = symbols.get(currency, currency)
    return f"{symbol}{amount:,.2f}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """
    Format value as percentage.
    
    Args:
        value: Value between 0 and 1
        decimals: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    return f"{value * 100:.{decimals}f}%"


def format_power(power_kw: float) -> str:
    """
    Format power value with appropriate units.
    
    Args:
        power_kw: Power in kilowatts
        
    Returns:
        Formatted string with units
    """
    if power_kw >= 1000:
        return f"{power_kw/1000:.2f} MW"
    elif power_kw >= 1:
        return f"{power_kw:.2f} kW"
    else:
        return f"{power_kw*1000:.2f} W"


def format_energy(energy_kwh: float) -> str:
    """
    Format energy value with appropriate units.
    
    Args:
        energy_kwh: Energy in kilowatt-hours
        
    Returns:
        Formatted string with units
    """
    if energy_kwh >= 1000:
        return f"{energy_kwh/1000:.2f} MWh"
    elif energy_kwh >= 1:
        return f"{energy_kwh:.2f} kWh"
    else:
        return f"{energy_kwh*1000:.2f} Wh"


def print_progress_bar(iteration: int, total: int, prefix: str = '', suffix: str = '', 
                      length: int = 50, fill: str = '█'):
    """
    Print a progress bar to console.
    
    Args:
        iteration: Current iteration
        total: Total iterations
        prefix: Prefix string
        suffix: Suffix string
        length: Length of progress bar
        fill: Fill character
    """
    percent = f"{100 * (iteration / float(total)):.1f}"
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='\r')
    
    if iteration == total:
        print()


if __name__ == "__main__":
    # Test utilities
    create_output_directories()
    
    test_config = {
        'test': 'value',
        'number': 123,
        'float': 45.67
    }
    
    save_configuration(test_config, 'output/test_config.json')
    loaded = load_configuration('output/test_config.json')
    print(f"Loaded config: {loaded}")
    
    print(format_currency(1234567.89, 'INR'))
    print(format_percentage(0.8534))
    print(format_power(1234.56))
    print(format_energy(987.65))
