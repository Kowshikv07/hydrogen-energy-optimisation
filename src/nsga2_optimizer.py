"""
NSGA-II Optimizer Module
========================
Wrapper for multi-objective optimization using NSGA-II algorithm.
Generates Pareto-optimal microgrid configurations.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any


class MicrogridOptimizer:
    """
    Wrapper for NSGA-II multi-objective optimization.
    """
    
    def __init__(self, power_forecast: Dict[str, np.ndarray], 
                 load_kw: float,
                 user_config: Dict[str, Any]):
        
        self.power_forecast = power_forecast
        self.load_kw = load_kw
        self.user_config = user_config
        self.solutions = None
        
        print(f"🎯 NSGA-II Optimizer initialized")
        print(f"   Load: {load_kw} kW constant")
        print(f"   Forecast: {len(power_forecast['total_power_kw'])} hours")
    
    def optimize(self, n_generations: int = 50, population_size: int = 100) -> List[Dict]:
        
        print(f"🚀 Running NSGA-II optimization...")
        print(f"   Generations: {n_generations}")
        print(f"   Population: {population_size}")
        print(f"   Objectives: Cost, Emissions, Grid Dependence (minimize all 3)")
        
        # Prepare data for existing layer3 module
        forecast_data = self._prepare_forecast_data()
        equipment_specs = self._load_equipment_specs()
        
        # Import and use existing layer3 optimization
        try:
            from backup.layer3_nsga2_optimization import (
                HydrogenMicrogridOptimizationProblem,
                NSGAIIOptimizer
            )
            
            # Create and run optimizer
            optimizer = NSGAIIOptimizer()
            optimizer.setup_optimization(forecast_data, equipment_specs)
            results = optimizer.run_optimization(n_generations=n_generations)
            
            # Extract solutions from results (layer3 returns 'solutions' not 'pareto_solutions')
            self.solutions = results.get('solutions', [])
            
            # Convert layer3 format to simplified format for compatibility
            simplified_solutions = []
            for sol in self.solutions:
                simplified_sol = {
                    'battery_capacity_kwh': sol['decision_variables']['battery_capacity_kwh'],
                    'electrolyzer_power_kw': sol['decision_variables']['electrolyzer_power_kw'],
                    'fuel_cell_power_kw': sol['decision_variables']['fuel_cell_power_kw'],
                    'h2_tank_capacity_kg': sol['decision_variables']['h2_tank_capacity_kg'],
                    'electrolyzer_type': sol['decision_variables']['electrolyzer_type'],
                    'fuel_cell_type': sol['decision_variables']['fuel_cell_type'],
                    'battery_type': sol['decision_variables']['battery_type'],
                    'total_cost_eur': sol['objectives']['total_cost_eur'],
                    'co2_emissions_kg': sol['objectives']['co2_emissions_kg'],
                    'grid_import_kwh': sol['objectives']['grid_dependence_kwh']
                }
                simplified_solutions.append(simplified_sol)
            
            self.solutions = simplified_solutions
            
            print(f"✅ Optimization complete!")
            print(f"   📊 Pareto frontier: {len(self.solutions)} solutions")
            print(f"   💰 Cost range: ₹{self._format_cost_range(self.solutions)}")
            print(f"   🌱 Emissions range: {self._format_emissions_range(self.solutions)}")
            print(f"   ⚡ Grid range: {self._format_grid_range(self.solutions)}")
            
            return self.solutions
            
        except ImportError:
            print("⚠️  Layer 3 optimization module not found, generating dummy solutions...")
            self.solutions = self._generate_dummy_solutions(population_size)
            return self.solutions
    
    def _prepare_forecast_data(self) -> Dict:
        """Prepare forecast data in format expected by layer3."""
        # Layer3 expects hourly_data as a dictionary of arrays, not list of dicts
        hourly_data = {
            'hour': list(range(24)),
            'solar_power_kw': [float(self.power_forecast['solar_power_kw'][h]) for h in range(24)],
            'wind_power_kw': [float(self.power_forecast['wind_power_kw'][h]) for h in range(24)],
            'total_generation_kw': [float(self.power_forecast['total_power_kw'][h]) for h in range(24)],
            'load_kw': [self.load_kw] * 24,  # Constant load for 24 hours
            'net_power_kw': [float(self.power_forecast['total_power_kw'][h] - self.load_kw) for h in range(24)]
        }
        
        return {
            'hourly_data': hourly_data,
            'solar_energy_kwh': self.power_forecast['solar_energy_kwh'],
            'wind_energy_kwh': self.power_forecast['wind_energy_kwh'],
            'total_energy_kwh': self.power_forecast['total_energy_kwh']
        }
    
    def _load_equipment_specs(self) -> Dict:
        """Load equipment specifications from system_config.json."""
        specs_path = Path('data/system_config.json')
        
        print(f"   📄 Loading system config from: {specs_path}")
        
        if specs_path.exists():
            with open(specs_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                
                # Flatten equipment options for layer3 compatibility
                # Layer3 expects direct keys like 'AEL', 'PEMEC', not nested in 'electrolyzer_options'
                equipment_specs = {}
                
                # Add electrolyzer types directly
                for el_type, el_specs in config.get('electrolyzer_options', {}).items():
                    equipment_specs[el_type] = el_specs
                
                # Add fuel cell types directly
                for fc_type, fc_specs in config.get('fuel_cell_options', {}).items():
                    equipment_specs[fc_type] = fc_specs
                
                # Add battery types directly
                for bat_type, bat_specs in config.get('battery_options', {}).items():
                    equipment_specs[bat_type] = bat_specs
                
                # Add other equipment specs
                equipment_specs['H2_TANK'] = config.get('h2_storage', {})
                # Add h2_energy_density from constants (LHV in kWh/kg)
                equipment_specs['H2_TANK']['h2_energy_density'] = config.get('constants', {}).get('lhv_kwh_per_kg', 33.33)
                
                equipment_specs['COMPRESSOR'] = config.get('compressor', {})
                equipment_specs['GRID'] = config.get('grid', {})
                equipment_specs['SOLAR_PV'] = config.get('solar_pv', {})
                equipment_specs['WIND_TURBINE'] = config.get('wind_turbine', {})
                equipment_specs['CONSTANTS'] = config.get('constants', {})
                
                # Add economic parameters
                equipment_specs['ECONOMIC'] = {
                    'discount_rate': 0.05,
                    'project_lifetime': 25,  # Changed from project_lifetime_years
                    'eur_to_inr': 85.0,
                    'grid_import_price': config.get('grid', {}).get('import_price_eur_per_kwh', 0.25),
                    'grid_export_price': config.get('grid', {}).get('export_price_eur_per_kwh', 0.1),
                    'co2_emission_factor': config.get('grid', {}).get('co2_emission_kg_per_kwh', 0.5)
                }
                
                return equipment_specs
        else:
            print(f"   ⚠️  System config not found, using defaults")
            return self._get_default_specs()
    
    def _get_default_specs(self) -> Dict:
        """Get default equipment specifications."""
        return {
            'electrolyzer_types': ['AEL', 'PEMEC', 'Other_EL'],
            'fuel_cell_types': ['PEMFC', 'SOFC', 'Other_FC'],
            'battery_types': ['LI_BATTERY', 'FLOW_BATTERY']
        }
    
    def _generate_dummy_solutions(self, n_solutions: int) -> List[Dict]:
        """Generate dummy solutions for testing."""
        solutions = []
        
        for i in range(n_solutions):
            solutions.append({
                'battery_capacity_kwh': 100 + i * 10,
                'electrolyzer_power_kw': 10 + i * 2,
                'fuel_cell_power_kw': 5 + i * 1,
                'h2_tank_capacity_kg': 50 + i * 5,
                'electrolyzer_type': ['AEL', 'PEMEC', 'Other_EL'][i % 3],
                'fuel_cell_type': ['PEMFC', 'SOFC', 'Other_FC'][i % 3],
                'battery_type': ['LI_BATTERY', 'FLOW_BATTERY'][i % 2],
                'total_cost_eur': 50000 + i * 1000 + np.random.randn() * 500,
                'co2_emissions_kg': 100 + i * 5 + np.random.randn() * 10,
                'grid_import_kwh': 50 + i * 2 + np.random.randn() * 5
            })
        
        return solutions
    
    def _format_cost_range(self, solutions: List[Dict]) -> str:
        """Format cost range for display."""
        costs = [s['total_cost_eur'] for s in solutions]
        min_cost = min(costs) * 85  # Convert EUR to INR
        max_cost = max(costs) * 85
        return f"{min_cost:,.0f} - {max_cost:,.0f}"
    
    def _format_emissions_range(self, solutions: List[Dict]) -> str:
        """Format emissions range for display."""
        emissions = [s['co2_emissions_kg'] for s in solutions]
        return f"{min(emissions):.2f} - {max(emissions):.2f} kg CO2"
    
    def _format_grid_range(self, solutions: List[Dict]) -> str:
        """Format grid import range for display."""
        grid = [s['grid_import_kwh'] for s in solutions]
        return f"{min(grid):.2f} - {max(grid):.2f} kWh"
    
    def save_results(self, filepath: str = 'output/pareto_solutions.json'):
        """
        Save optimization results to file.
        
        Args:
            filepath: Path to save JSON file
        """
        if self.solutions is None:
            raise ValueError("No solutions to save. Run optimize() first.")
        
        # Create output directory
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        # Save solutions
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.solutions, f, indent=2)
        
        print(f"💾 Solutions saved to: {filepath}")


if __name__ == "__main__":
    # Test optimizer with REAL DATA from LSTM forecasting
    print("="*60)
    print("TESTING NSGA-II OPTIMIZER WITH REAL DATA")
    print("="*60)
    
    # Import required modules
    from data_loader import DataLoader
    from lstm_forecaster import WeatherForecaster
    from power_calculator import PowerCalculator
    
    # Step 1: Load real meteorological data
    print("\n📂 Step 1: Loading real data...")
    data_loader = DataLoader('data/preprocessed_power_data.csv')
    data_loader.load_and_preprocess_data()
    recent_data = data_loader.get_recent_data(hours=168)
    
    # Step 2: Generate real LSTM forecast
    print("\n🧠 Step 2: Generating LSTM weather forecast...")
    forecaster = WeatherForecaster()
    weather_forecast = forecaster.forecast_24h(recent_data)
    
    # Step 3: Calculate real power generation from forecast
    print("\n⚡ Step 3: Calculating power generation from forecast...")
    user_config = {
        'num_panels': 50,
        'panel_area_m2': 20.0,
        'solar_efficiency': 0.20,
        'num_turbines': 1,
        'rotor_diameter_m': 10.0,
        'wind_efficiency': 0.35,
        'rated_power_kw': 50.0,
        'avg_load_kw': 100.0,
        'location': 'Karnataka, India'
    }
    
    calculator = PowerCalculator(
        num_panels=user_config['num_panels'],
        panel_area_m2=user_config['panel_area_m2'],
        solar_efficiency=user_config['solar_efficiency'],
        num_turbines=user_config['num_turbines'],
        rotor_diameter_m=user_config['rotor_diameter_m'],
        wind_efficiency=user_config['wind_efficiency'],
        rated_power_kw=user_config['rated_power_kw']
    )
    
    power_forecast = calculator.calculate_24h_power(weather_forecast)
    
    print(f"\n📊 Real Power Forecast Generated:")
    print(f"   Solar: {power_forecast['solar_energy_kwh']:.2f} kWh/day")
    print(f"   Wind: {power_forecast['wind_energy_kwh']:.2f} kWh/day")
    print(f"   Total: {power_forecast['total_energy_kwh']:.2f} kWh/day")
    
    # Step 4: Run optimization with real data
    print("\n🎯 Step 4: Running NSGA-II optimization with real data...")
    optimizer = MicrogridOptimizer(
        power_forecast=power_forecast,
        load_kw=user_config['avg_load_kw'],
        user_config=user_config
    )
    
    # Run optimization
    solutions = optimizer.optimize(n_generations=10, population_size=20)
    
    print(f"\n✅ Generated {len(solutions)} Pareto-optimal solutions from REAL DATA")
    print(f"\nBest solution (lowest cost):")
    best = min(solutions, key=lambda x: x['total_cost_eur'])
    for key, value in best.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
