"""
Data Loader Module
==================
Loads and preprocesses NASA POWER meteorological data for specified coordinates.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional


class DataLoader:
    
    def __init__(self, data_filepath: str = 'data/preprocessed_power_data.csv'):
        
        self.data_filepath = data_filepath
        self.data = None
        self.feature_cols = None
        
    def load_and_preprocess_data(self, latitude: Optional[float] = None, 
                                longitude: Optional[float] = None) -> pd.DataFrame:
        
        print(f"📂 Loading data from: {self.data_filepath}")
        
        # Load data
        if not Path(self.data_filepath).exists():
            raise FileNotFoundError(f"Data file not found: {self.data_filepath}")
        
        # Read preprocessed CSV (no header skipping needed)
        self.data = pd.read_csv(self.data_filepath)
        
        # Parse datetime
        self.data['datetime'] = pd.to_datetime(self.data['datetime'])
        
        # Data is already preprocessed with all features
        # Model expects EXACTLY these 12 features (trained in notebook):
        # 5 weather: ALLSKY_SFC_SW_DWN, ALLSKY_SFC_SW_DNI, ALLSKY_SFC_SW_DIFF, WS10M, WS50M
        # 7 temporal: hour_sin, hour_cos, day_sin, day_cos, day_of_week, is_weekend, is_daytime
        
        weather_features = [
            'ALLSKY_SFC_SW_DWN',   # Solar irradiance (W/m²)
            'ALLSKY_SFC_SW_DNI',   # Direct Normal Irradiance
            'ALLSKY_SFC_SW_DIFF',  # Diffuse Horizontal Irradiance
            'WS10M',               # Wind speed at 10m (m/s)
            'WS50M',               # Wind speed at 50m (m/s)
        ]
        
        temporal_features = [
            'hour_sin', 'hour_cos',     # Hour of day encoding
            'day_sin', 'day_cos',       # Day of year encoding
            'day_of_week',              # Day of week (0-6)
            'is_weekend',               # Weekend indicator (0/1)
            'is_daytime',               # Daytime indicator (0/1)
        ]
        
        self.feature_cols = weather_features + temporal_features
        
        print(f"✅ Data loaded: {len(self.data)} records")
        print(f"   Date range: {self.data['datetime'].min()} to {self.data['datetime'].max()}")
        print(f"   Features: {len(self.feature_cols)} total")
        
        return self.data
    
    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        
        df['hour'] = df['datetime'].dt.hour
        df['day'] = df['datetime'].dt.day
        df['month'] = df['datetime'].dt.month
        df['day_of_year'] = df['datetime'].dt.dayofyear
        
        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
        
        return df
    
    def get_recent_data(self, hours: int = 168) -> pd.DataFrame:
        
        if self.data is None:
            raise ValueError("Data not loaded. Call load_and_preprocess_data() first.")
        
        recent = self.data.tail(hours).copy()
        
        # Extract only feature columns
        feature_data = recent[self.feature_cols].copy()
        
        print(f"📊 Retrieved {len(feature_data)} hours of recent data")
        print(f"   Time range: {recent['datetime'].min()} to {recent['datetime'].max()}")
        
        return feature_data
    
    def get_statistics(self) -> Dict[str, Any]:
       
        if self.data is None:
            raise ValueError("Data not loaded. Call load_and_preprocess_data() first.")
        
        stats = {
            'total_records': len(self.data),
            'start_date': str(self.data['datetime'].min()),
            'end_date': str(self.data['datetime'].max()),
            'missing_values': self.data[self.feature_cols].isnull().sum().to_dict(),
            'weather_stats': {}
        }
        
        # Weather parameter statistics
        weather_params = ['ALLSKY_SFC_SW_DWN', 'WS10M', 'T2M', 'RH2M', 'PRECTOTCORR']
        for param in weather_params:
            if param in self.data.columns:
                stats['weather_stats'][param] = {
                    'mean': float(self.data[param].mean()),
                    'std': float(self.data[param].std()),
                    'min': float(self.data[param].min()),
                    'max': float(self.data[param].max())
                }
        
        return stats


if __name__ == "__main__":
    # Test data loader
    loader = DataLoader()
    data = loader.load_and_preprocess_data()
    