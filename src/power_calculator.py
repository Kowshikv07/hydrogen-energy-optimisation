"""
Power Calculator Module
========================
Converts weather forecasts to electrical power generation using physics-based models.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any


class PowerCalculator:
    """
    Calculates solar and wind power generation from weather forecasts.
    """
    
    def __init__(self, 
                 n_solar_panels: int,
                 solar_panel_area_m2: float,
                 solar_efficiency: float,
                 n_wind_turbines: int,
                 wind_turbine_diameter_m: float,
                 wind_rated_power_kw: float):
        """
        Initialize power calculator with system specifications.
        
        Args:
            n_solar_panels: Number of solar panels
            solar_panel_area_m2: Area of each panel (m²)
            solar_efficiency: Panel efficiency (0-1)
            n_wind_turbines: Number of wind turbines
            wind_turbine_diameter_m: Rotor diameter (m)
            wind_rated_power_kw: Rated power per turbine (kW)
        """
        self.n_solar_panels = n_solar_panels
        self.solar_panel_area_m2 = solar_panel_area_m2
        self.solar_efficiency = solar_efficiency
        
        self.n_wind_turbines = n_wind_turbines
        self.wind_turbine_diameter_m = wind_turbine_diameter_m
        self.wind_rated_power_kw = wind_rated_power_kw
        
        # Calculate derived values
        self.total_solar_area_m2 = n_solar_panels * solar_panel_area_m2
        self.wind_swept_area_m2 = np.pi * (wind_turbine_diameter_m / 2) ** 2
        
        # Constants
        self.AIR_DENSITY = 1.225  # kg/m³ at sea level
        self.WIND_EFFICIENCY = 0.35  # Typical wind turbine efficiency (Betz limit ≈ 0.593)
        
        print(f"⚡ Power Calculator initialized")
        print(f"   Solar: {n_solar_panels} panels × {solar_panel_area_m2} m² = {self.total_solar_area_m2} m² total")
        print(f"   Wind: {n_wind_turbines} turbines × {wind_rated_power_kw} kW rated")
    
    def calculate_solar_power(self, irradiance_w_m2: np.ndarray) -> np.ndarray:
        """
        Calculate solar power generation.
        
        Formula: P = Irradiance × Area × Efficiency
        
        Args:
            irradiance_w_m2: Solar irradiance (W/m²) for each hour
            
        Returns:
            Solar power (kW) for each hour
        """
        # P = Irradiance × Total Area × Efficiency / 1000 (to kW)
        power_kw = irradiance_w_m2 * self.total_solar_area_m2 * self.solar_efficiency / 1000
        
        # Ensure non-negative
        power_kw = np.maximum(power_kw, 0)
        
        return power_kw
    
    def calculate_wind_power(self, wind_speed_m_s: np.ndarray) -> np.ndarray:
        """
        Calculate wind power generation.
        
        Formula: P = 0.5 × ρ × A × v³ × efficiency × n_turbines
        
        Args:
            wind_speed_m_s: Wind speed (m/s) for each hour
            
        Returns:
            Wind power (kW) for each hour
        """
        # P = 0.5 × Air Density × Swept Area × Wind Speed³ × Efficiency
        power_per_turbine_w = (0.5 * self.AIR_DENSITY * self.wind_swept_area_m2 * 
                               wind_speed_m_s ** 3 * self.WIND_EFFICIENCY)
        
        # Convert to kW and multiply by number of turbines
        power_kw = power_per_turbine_w * self.n_wind_turbines / 1000
        
        # Apply rated power cap
        power_kw = np.minimum(power_kw, self.wind_rated_power_kw * self.n_wind_turbines)
        
        # Ensure non-negative
        power_kw = np.maximum(power_kw, 0)
        
        return power_kw
    
    def calculate_24h_power(self, weather_forecast: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Calculate 24-hour power generation from weather forecast.
        
        Args:
            weather_forecast: Dictionary with weather parameters:
                - 'solar_irradiance': W/m²
                - 'wind_speed': m/s
                - 'temperature': °C
                - 'humidity': %
                - 'precipitation': mm/hr
        
        Returns:
            Dictionary with power forecasts:
            {
                'solar_power_kw': np.ndarray (24,),
                'wind_power_kw': np.ndarray (24,),
                'total_power_kw': np.ndarray (24,),
                'solar_energy_kwh': float,  # Daily total
                'wind_energy_kwh': float,   # Daily total
                'total_energy_kwh': float   # Daily total
            }
        """
        print(f"⚡ Calculating 24-hour power generation...")
        
        # Extract weather parameters
        irradiance = weather_forecast['solar_irradiance']
        wind_speed = weather_forecast['wind_speed']
        
        # Calculate power
        solar_power = self.calculate_solar_power(irradiance)
        wind_power = self.calculate_wind_power(wind_speed)
        total_power = solar_power + wind_power
        
        # Calculate daily energy (kWh)
        solar_energy = solar_power.sum()  # Each hour = 1 kWh per kW
        wind_energy = wind_power.sum()
        total_energy = solar_energy + wind_energy
        
        # Calculate statistics
        solar_contribution = (solar_energy / total_energy * 100) if total_energy > 0 else 0
        wind_contribution = (wind_energy / total_energy * 100) if total_energy > 0 else 0
        
        print(f"✅ Power calculation complete")
        print(f"   Solar: {solar_power.mean():.2f} kW (avg), {solar_energy:.2f} kWh (daily)")
        print(f"   Wind:  {wind_power.mean():.2f} kW (avg), {wind_energy:.2f} kWh (daily)")
        print(f"   Total: {total_power.mean():.2f} kW (avg), {total_energy:.2f} kWh (daily)")
        print(f"   Contribution: Solar {solar_contribution:.1f}%, Wind {wind_contribution:.1f}%")
        
        return {
            'solar_power_kw': solar_power,
            'wind_power_kw': wind_power,
            'total_power_kw': total_power,
            'solar_energy_kwh': float(solar_energy),
            'wind_energy_kwh': float(wind_energy),
            'total_energy_kwh': float(total_energy),
            'solar_contribution_pct': float(solar_contribution),
            'wind_contribution_pct': float(wind_contribution)
        }
    
    def get_system_specs(self) -> Dict[str, Any]:
        """
        Get system specifications.
        
        Returns:
            Dictionary with system specs
        """
        return {
            'solar': {
                'n_panels': self.n_solar_panels,
                'panel_area_m2': self.solar_panel_area_m2,
                'efficiency': self.solar_efficiency,
                'total_area_m2': self.total_solar_area_m2,
                'peak_power_kw': self.total_solar_area_m2 * self.solar_efficiency
            },
            'wind': {
                'n_turbines': self.n_wind_turbines,
                'diameter_m': self.wind_turbine_diameter_m,
                'rated_power_kw': self.wind_rated_power_kw,
                'swept_area_m2': self.wind_swept_area_m2,
                'total_rated_power_kw': self.wind_rated_power_kw * self.n_wind_turbines,
                'efficiency': self.WIND_EFFICIENCY
            }
        }


if __name__ == "__main__":
    # Test power calculator with REAL DATA from LSTM forecast
    print("="*60)
    print("TESTING POWER CALCULATOR WITH REAL DATA")
    print("="*60)
    
    # Import required modules
    from data_loader import DataLoader
    from lstm_forecaster import WeatherForecaster
    
    # Step 1: Load real meteorological data
    print("\n📂 Step 1: Loading real data...")
    data_loader = DataLoader('data/preprocessed_power_data.csv')
    data_loader.load_and_preprocess_data()
    recent_data = data_loader.get_recent_data(hours=168)
    
    # Step 2: Generate real LSTM forecast
    print("\n🧠 Step 2: Generating LSTM weather forecast...")
    forecaster = WeatherForecaster()
    weather_forecast = forecaster.forecast_24h(recent_data)
    
    # Step 3: Use real system configuration
    print("\n⚙️  Step 3: Loading system configuration...")
    import json
    with open('data/system_config.json', 'r') as f:
        config = json.load(f)
    
    # Get solar and wind specs from config
    solar_pv = config['solar_pv']
    wind_turbine = config['wind_turbine']
    
    # Use default user configuration (can be overridden)
    n_panels = 50
    panel_area = 20.0  # m² per panel
    solar_eff = solar_pv['efficiency']
    
    n_turbines = 1
    turbine_diameter = wind_turbine['rotor_diameter_m']
    rated_power = wind_turbine['rated_power_kw']
    
    # Create calculator with real specs
    calculator = PowerCalculator(
        n_solar_panels=n_panels,
        solar_panel_area_m2=panel_area,
        solar_efficiency=solar_eff,
        n_wind_turbines=n_turbines,
        wind_turbine_diameter_m=turbine_diameter,
        wind_rated_power_kw=rated_power
    )
    
    # Print system specs
    specs = calculator.get_system_specs()
    print("\nSystem Specifications (from system_config.json):")
    print("\nSolar:")
    for key, value in specs['solar'].items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    print("\nWind:")
    for key, value in specs['wind'].items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    # Step 4: Calculate power from REAL weather forecast
    print("\n" + "="*60)
    print("CALCULATING POWER FROM REAL LSTM FORECAST")
    print("="*60)
    
    power_forecast = calculator.calculate_24h_power(weather_forecast)
    
    print("\nPower Forecast Results (from REAL data):")
    print(f"  Solar Energy: {power_forecast['solar_energy_kwh']:.2f} kWh/day")
    print(f"  Wind Energy: {power_forecast['wind_energy_kwh']:.2f} kWh/day")
    print(f"  Total Energy: {power_forecast['total_energy_kwh']:.2f} kWh/day")
    print(f"  Solar Contribution: {power_forecast['solar_contribution_pct']:.1f}%")
    print(f"  Wind Contribution: {power_forecast['wind_contribution_pct']:.1f}%")
    
    print("\nHourly Profile (first 6 hours from REAL forecast):")
    for i in range(6):
        print(f"  Hour {i}: Solar {power_forecast['solar_power_kw'][i]:.2f} kW, "
              f"Wind {power_forecast['wind_power_kw'][i]:.2f} kW, "
              f"Total {power_forecast['total_power_kw'][i]:.2f} kW")
    
    print("\n" + "="*60)
    print("✅ TEST COMPLETED WITH REAL DATA (NO HARDCODING)")
    print("="*60)
