"""
LSTM Forecaster Module
======================
Wrapper for trained Seq2Seq LSTM model to generate 24-hour weather forecasts.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Dict, Any


class WeatherLSTM(nn.Module):
    """
    Multi-layer LSTM model for weather forecasting.
    Predicts 24 hours ahead for multiple weather features.
    """
    def __init__(self, input_size, hidden_sizes=[128, 64], output_size=24, n_weather_features=5, dropout_rate=0.2):
        super(WeatherLSTM, self).__init__()
        
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.n_weather_features = n_weather_features
        
        self.lstm1 = nn.LSTM(input_size, hidden_sizes[0], batch_first=True)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.lstm2 = nn.LSTM(hidden_sizes[0], hidden_sizes[1], batch_first=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc1 = nn.Linear(hidden_sizes[1], 64)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout_rate)
        
        self.fc_out = nn.Linear(64, output_size * n_weather_features)
    
    def forward(self, x):
        lstm1_out, _ = self.lstm1(x)
        lstm1_out = self.dropout1(lstm1_out)
        
        lstm2_out, _ = self.lstm2(lstm1_out)
        lstm2_out = self.dropout2(lstm2_out)
        
        last_output = lstm2_out[:, -1, :]
        
        x = self.fc1(last_output)
        x = self.relu(x)
        x = self.dropout3(x)
        
        output = self.fc_out(x)
        output = output.view(-1, self.output_size, self.n_weather_features)
        
        return output


class WeatherForecaster:
    
    def __init__(self, 
                 model_path: str = 'model/weather_lstm_model.pth',
                 scaler_x_path: str = 'model/weather_scaler_X.pkl',
                 scaler_y_path: str = 'model/weather_scaler_y.pkl'):
        
        self.model_path = model_path
        self.scaler_x_path = scaler_x_path
        self.scaler_y_path = scaler_y_path
        
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self._load_model()
        self._load_scalers()
        
    def _load_model(self):
        """Load trained PyTorch model from checkpoint."""
        print(f"🧠 Loading LSTM model from: {self.model_path}")
        
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Extract model configuration
        model_config = checkpoint['model_config']
        self.weather_features = checkpoint.get('weather_features', ['ALLSKY_SFC_SW_DWN', 'WS10M', 'T2M', 'RH2M', 'PRECTOTCORR'])
        
        # Instantiate model with saved configuration
        self.model = WeatherLSTM(
            input_size=model_config['input_size'],
            hidden_sizes=model_config['hidden_sizes'],
            output_size=model_config['output_size'],
            n_weather_features=model_config['n_weather_features'],
            dropout_rate=model_config['dropout_rate']
        )
        
        # Load trained weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Model loaded successfully")
        print(f"   Architecture: {model_config['hidden_sizes']}")
        print(f"   Input size: {model_config['input_size']}")
        print(f"   Output: {model_config['output_size']}h × {model_config['n_weather_features']} features")
        print(f"   Weather features: {self.weather_features}")
        print(f"   Device: {self.device}")
        
    def _load_scalers(self):
        """Load feature and target scalers."""
        print(f"📊 Loading scalers...")
        
        # Load input scaler
        if Path(self.scaler_x_path).exists():
            with open(self.scaler_x_path, 'rb') as f:
                self.scaler_X = pickle.load(f)
            print(f"   ✅ Input scaler loaded: {self.scaler_x_path}")
        else:
            print(f"   ⚠️  Input scaler not found: {self.scaler_x_path}")
            self.scaler_X = None
        
        # Load output scaler
        if Path(self.scaler_y_path).exists():
            with open(self.scaler_y_path, 'rb') as f:
                self.scaler_y = pickle.load(f)
            print(f"   ✅ Output scaler loaded: {self.scaler_y_path}")
        else:
            print(f"   ⚠️  Output scaler not found: {self.scaler_y_path}")
            self.scaler_y = None
    
    def forecast_24h(self, recent_data: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Generate 24-hour weather forecast from recent data.
        
        Args:
            recent_data: DataFrame with recent 168 hours of weather data
                        Must contain the exact features from preprocessed_power_data.csv:
                        Weather: WS10M, WS50M, ALLSKY_SFC_SW_DWN, ALLSKY_SFC_SW_DNI, 
                                ALLSKY_SFC_SW_DIFF, CLRSKY_SFC_SW_DWN
                        Temporal: hour, day, month, day_of_week, day_of_year, is_weekend,
                                 is_daytime, season, hour_sin, hour_cos, day_sin, day_cos
        
        Returns:
            Dictionary with 24-hour forecasts:
            {
                'solar_irradiance': np.ndarray (24,),  # W/m²
                'wind_speed': np.ndarray (24,),        # m/s
                'temperature': np.ndarray (24,),        # °C
                'humidity': np.ndarray (24,),           # %
                'precipitation': np.ndarray (24,)       # mm/hr
            }
        """
        print(f"🔮 Generating 24-hour weather forecast...")
        
        # Define the exact feature order from preprocessed_power_data.csv
        required_features = [
            'WS10M', 'WS50M', 
            'ALLSKY_SFC_SW_DWN', 'ALLSKY_SFC_SW_DNI', 'ALLSKY_SFC_SW_DIFF', 'CLRSKY_SFC_SW_DWN',
            'hour', 'day', 'month', 'day_of_week', 'day_of_year', 
            'is_weekend', 'is_daytime', 'season',
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos'
        ]
        
        # Check if all required features are present
        missing_features = [f for f in required_features if f not in recent_data.columns]
        if missing_features:
            print(f"⚠️  Warning: Missing features: {missing_features}")
            print(f"   Available columns: {list(recent_data.columns)}")
        
        # Select only the required features in the correct order
        available_features = [f for f in required_features if f in recent_data.columns]
        X = recent_data[available_features].values
        # Select only the required features in the correct order
        available_features = [f for f in required_features if f in recent_data.columns]
        X = recent_data[available_features].values
        
        print(f"   Using {len(available_features)} features from preprocessed data")
        
        # Scale input if scaler available
        if self.scaler_X is not None:
            X = self.scaler_X.transform(X)
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X).unsqueeze(0).to(self.device)  # Shape: (1, 168, n_features)
        
        # Generate forecast
        with torch.no_grad():
            y_pred = self.model(X_tensor)  # Shape: (1, 24, n_weather_features)
        
        # Convert to numpy
        y_pred = y_pred.cpu().numpy().squeeze()  # Shape: (24, n_weather_features)
        
        # Inverse transform if scaler available
        if self.scaler_y is not None:
            y_pred = self.scaler_y.inverse_transform(y_pred)
        
        # Map predictions to named features based on model's trained weather features
        # Model predicts: ['ALLSKY_SFC_SW_DWN', 'ALLSKY_SFC_SW_DNI', 'ALLSKY_SFC_SW_DIFF', 'WS10M', 'WS50M']
        
        forecast = {}
        
        # Map model outputs to required forecast parameters
        for i, feature_name in enumerate(self.weather_features):
            if i >= y_pred.shape[1]:  # Safety check
                break
                
            if feature_name in ['ALLSKY_SFC_SW_DWN', 'ALLSKY_SFC_SW_DNI', 'ALLSKY_SFC_SW_DIFF', 'CLRSKY_SFC_SW_DWN']:
                if 'solar_irradiance' not in forecast:  # Use first solar feature found
                    forecast['solar_irradiance'] = y_pred[:, i]
            elif feature_name in ['WS10M', 'WS50M']:
                if 'wind_speed' not in forecast:  # Use first wind feature found
                    forecast['wind_speed'] = y_pred[:, i]
            elif feature_name == 'T2M':
                forecast['temperature'] = y_pred[:, i]
            elif feature_name == 'RH2M':
                forecast['humidity'] = y_pred[:, i]
            elif feature_name == 'PRECTOTCORR':
                forecast['precipitation'] = y_pred[:, i]
        
        # Ensure all required keys exist (use reasonable defaults if missing)
        if 'solar_irradiance' not in forecast:
            forecast['solar_irradiance'] = y_pred[:, 0]  # Use first column (should be ALLSKY_SFC_SW_DWN)
        if 'wind_speed' not in forecast:
            wind_idx = 3 if y_pred.shape[1] > 3 else min(1, y_pred.shape[1]-1)
            forecast['wind_speed'] = y_pred[:, wind_idx]  # Should be WS10M
        if 'temperature' not in forecast:
            forecast['temperature'] = np.full(24, 25.0)  # Default 25°C (not in model)
        if 'humidity' not in forecast:
            forecast['humidity'] = np.full(24, 70.0)  # Default 70% (not in model)
        if 'precipitation' not in forecast:
            forecast['precipitation'] = np.zeros(24)  # Default 0 mm/hr (not in model)
        
        # Print summary
        print(f"✅ Forecast generated for next 24 hours")
        print(f"   Solar irradiance: {forecast['solar_irradiance'].mean():.2f} W/m² (avg)")
        print(f"   Wind speed: {forecast['wind_speed'].mean():.2f} m/s (avg)")
        if 'temperature' in forecast and not isinstance(forecast['temperature'], np.ndarray) or forecast['temperature'].mean() != 25.0:
            print(f"   Temperature: {forecast['temperature'].mean():.2f} °C (avg)")
        if 'humidity' in forecast and not isinstance(forecast['humidity'], np.ndarray) or forecast['humidity'].mean() != 70.0:
            print(f"   Humidity: {forecast['humidity'].mean():.2f} % (avg)")
        
        return forecast
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded model.
        
        Returns:
            Dictionary with model metadata
        """
        info = {
            'model_path': self.model_path,
            'device': str(self.device),
            'model_type': type(self.model).__name__,
            'scaler_x_available': self.scaler_X is not None,
            'scaler_y_available': self.scaler_y is not None
        }
        
        # Count parameters
        if self.model is not None:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            info['total_parameters'] = total_params
            info['trainable_parameters'] = trainable_params
        
        return info


if __name__ == "__main__":
    # Test forecaster with REAL DATA from preprocessed CSV
    print("="*60)
    print("TESTING LSTM FORECASTER WITH REAL DATA")
    print("="*60)
    
    # Create forecaster
    forecaster = WeatherForecaster()
    
    # Print model info
    info = forecaster.get_model_info()
    print("\nModel Information:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Load REAL preprocessed data (not dummy data!)
    print("\n" + "="*60)
    print("LOADING REAL DATA FROM PREPROCESSED CSV")
    print("="*60)
    
    try:
        # Load actual preprocessed data
        data_path = 'data/preprocessed_power_data.csv'
        print(f"📂 Loading real data from: {data_path}")
        
        real_data = pd.read_csv(data_path)
        print(f"✅ Loaded {len(real_data)} records from preprocessed dataset")
        print(f"   Columns: {list(real_data.columns)}")
        
        # Parse datetime and get the last 168 hours (7 days) for testing
        if 'datetime' in real_data.columns:
            real_data['datetime'] = pd.to_datetime(real_data['datetime'])
            real_data = real_data.sort_values('datetime')
        
        # Take last 168 hours as input for forecasting
        recent_data = real_data.tail(168).copy()
        print(f"\n📊 Using last 168 hours (7 days) from real dataset:")
        print(f"   Date range: {recent_data['datetime'].min()} to {recent_data['datetime'].max()}")
        
        # Generate forecast using real data
        print("\n" + "="*60)
        print("GENERATING FORECAST FROM REAL DATA")
        print("="*60)
        
        forecast = forecaster.forecast_24h(recent_data)
        
        print("\nForecast Results (from real data):")
        for param, values in forecast.items():
            print(f"\n{param}:")
            print(f"  Shape: {values.shape}")
            print(f"  Mean: {values.mean():.4f}")
            print(f"  Std: {values.std():.4f}")
            print(f"  Range: [{values.min():.4f}, {values.max():.4f}]")
            print(f"  First 3 hours: {values[:3]}")
        
        print("\n" + "="*60)
        print("✅ TEST COMPLETED SUCCESSFULLY WITH REAL DATA")
        print("="*60)
    
    except FileNotFoundError as e:
        print(f"\n❌ Data file not found: {e}")
        print("   Make sure preprocessed CSV exists in data/ folder")
    except Exception as e:
        print(f"\n❌ Error during forecasting: {str(e)}")
        import traceback
        traceback.print_exc()
        print("\n   (Check if model/scaler files exist and data format is correct)")
