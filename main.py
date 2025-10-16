"""
Hydrogen Microgrid Optimization System - Main Entry Point
==========================================================

Complete pipeline from user input to optimized system design:
1. Get user inputs (solar panels, wind turbines, location)
2. Load/preprocess meteorological data
3. Forecast weather using LSTM
4. Convert weather to power generation
5. Optimize system using NSGA-II
6. Rank solutions using TOPSIS
7. Simulate hourly operation
8. Display comprehensive results

Author: Hydrogen Microgrid Optimization Team
Date: October 2025
"""

import os
import sys
import json
from datetime import datetime
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import custom modules
from src.user_interface import get_user_inputs, display_welcome
from src.data_loader import DataLoader
from src.lstm_forecaster import WeatherForecaster
from src.power_calculator import PowerCalculator
from src.nsga2_optimizer import MicrogridOptimizer
from src.topsis_ranker import TOPSISRanker
from src.operation_simulator import OperationSimulator
from src.results_visualizer import ResultsVisualizer
from src.utils import create_output_directories, save_configuration


def main():
    """
    Main execution function for the hydrogen microgrid optimization pipeline.
    """
    print("="*80)
    print("  HYDROGEN MICROGRID OPTIMIZATION SYSTEM")
    print("  5-Layer Intelligent Decision Support System")
    print("="*80)
    print()
    
    # ========== INITIALIZATION ==========
    display_welcome()
    create_output_directories()
    
    # ========== STEP 1: USER INPUTS ==========
    print("\n" + "="*80)
    print("STEP 1: USER CONFIGURATION")
    print("="*80)
    
    user_config = get_user_inputs()
    save_configuration(user_config, 'output/user_config.json')
    
    print("\n✅ Configuration saved!")
    print(f"   Solar Panels: {user_config['n_solar_panels']} panels")
    print(f"   Panel Area: {user_config['solar_panel_area_m2']} m²/panel")
    print(f"   Wind Turbines: {user_config['n_wind_turbines']} turbines")
    print(f"   Turbine Diameter: {user_config['wind_turbine_diameter_m']} m")
    print(f"   Location: {user_config['latitude']}°N, {user_config['longitude']}°E")
    print(f"   Load: {user_config['avg_load_kw']} kW avg, {user_config['peak_load_kw']} kW peak")
    
    # ========== STEP 2: DATA LOADING ==========
    print("\n" + "="*80)
    print("STEP 2: DATA LOADING & PREPROCESSING")
    print("="*80)
    
    data_loader = DataLoader()
    data_loader.load_and_preprocess_data(
        latitude=user_config['latitude'],
        longitude=user_config['longitude']
    )
    
    print("✅ Meteorological data loaded and preprocessed!")
    print(f"   Records: {len(data_loader.data)} hours")
    print(f"   Features: {len(data_loader.feature_cols)} parameters")
    
    # ========== STEP 3: LSTM WEATHER FORECASTING ==========
    print("\n" + "="*80)
    print("STEP 3: LSTM WEATHER FORECASTING (24-Hour Ahead)")
    print("="*80)
    
    forecaster = WeatherForecaster(
        model_path='model/weather_lstm_model.pth',
        scaler_x_path='model/weather_scaler_X.pkl',
        scaler_y_path='model/weather_scaler_y.pkl'
    )
    
    # Use latest 7 days of data for forecasting
    weather_forecast = forecaster.forecast_24h(data_loader.get_recent_data(hours=168))
    
    print("✅ Weather forecast complete!")
    print(f"   Forecast horizon: 24 hours")
    print(f"   Weather parameters: {len(weather_forecast.keys())} types")
    print(f"   Average solar irradiance: {weather_forecast['solar_irradiance'].mean():.1f} W/m²")
    print(f"   Average wind speed: {weather_forecast['wind_speed'].mean():.1f} m/s")
    
    # Save forecast
    forecast_data = {k: v.tolist() for k, v in weather_forecast.items()}
    save_configuration(forecast_data, 'output/weather_forecast.json')
    
    # ========== STEP 4: POWER GENERATION CALCULATION ==========
    print("\n" + "="*80)
    print("STEP 4: POWER GENERATION CALCULATION")
    print("="*80)
    
    power_calc = PowerCalculator(
        n_solar_panels=user_config['n_solar_panels'],
        solar_panel_area_m2=user_config['solar_panel_area_m2'],
        solar_efficiency=user_config['solar_efficiency'],
        n_wind_turbines=user_config['n_wind_turbines'],
        wind_turbine_diameter_m=user_config['wind_turbine_diameter_m'],
        wind_rated_power_kw=user_config['wind_rated_power_kw']
    )
    
    power_forecast = power_calc.calculate_24h_power(weather_forecast)
    
    # Save power forecast
    power_data = {
        'solar_power_kw': power_forecast['solar_power_kw'].tolist(),
        'wind_power_kw': power_forecast['wind_power_kw'].tolist(),
        'total_power_kw': power_forecast['total_power_kw'].tolist(),
        'solar_energy_kwh': power_forecast['solar_energy_kwh'],
        'wind_energy_kwh': power_forecast['wind_energy_kwh'],
        'total_energy_kwh': power_forecast['total_energy_kwh']
    }
    save_configuration(power_data, 'output/power_forecast.json')
    
    print("✅ Power generation calculated!")
    print(f"   Solar Power:")
    print(f"      Average: {power_forecast['solar_power_kw'].mean():.2f} kW")
    print(f"      Peak: {power_forecast['solar_power_kw'].max():.2f} kW")
    print(f"      Daily: {power_forecast['solar_energy_kwh']:.2f} kWh")
    print(f"   Wind Power:")
    print(f"      Average: {power_forecast['wind_power_kw'].mean():.2f} kW")
    print(f"      Peak: {power_forecast['wind_power_kw'].max():.2f} kW")
    print(f"      Daily: {power_forecast['wind_energy_kwh']:.2f} kWh")
    print(f"   Total Power:")
    print(f"      Average: {power_forecast['total_power_kw'].mean():.2f} kW")
    print(f"      Peak: {power_forecast['total_power_kw'].max():.2f} kW")
    print(f"      Daily Energy: {power_forecast['total_energy_kwh']:.2f} kWh")
    
    # ========== STEP 5: NSGA-II OPTIMIZATION ==========
    print("\n" + "="*80)
    print("STEP 5: NSGA-II MULTI-OBJECTIVE OPTIMIZATION")
    print("="*80)
    
    optimizer = MicrogridOptimizer(
        power_forecast=power_forecast,
        load_kw=user_config['avg_load_kw'],
        user_config=user_config
    )
    
    print("🚀 Running NSGA-II optimization...")
    print(f"   This may take 1-2 minutes...")
    
    pareto_solutions = optimizer.optimize(n_generations=50, population_size=100)
    
    print("✅ Optimization complete!")
    print(f"   Pareto-optimal solutions: {len(pareto_solutions)}")
    print(f"   Objectives: Minimize cost, emissions, grid dependence")
    
    optimizer.save_results('output/pareto_solutions.json')
    
    # ========== STEP 6: TOPSIS DECISION MAKING ==========
    print("\n" + "="*80)
    print("STEP 6: TOPSIS MULTI-CRITERIA DECISION MAKING")
    print("="*80)
    
    ranker = TOPSISRanker(
        solutions=pareto_solutions,
        weights={
            'cost': user_config.get('weight_cost', 0.4),
            'emissions': user_config.get('weight_emissions', 0.3),
            'grid': user_config.get('weight_grid', 0.3)
        }
    )
    
    print("📊 Applying TOPSIS ranking...")
    print(f"   Weights: Cost={ranker.weights['cost']:.0%}, "
          f"Emissions={ranker.weights['emissions']:.0%}, "
          f"Grid={ranker.weights['grid']:.0%}")
    
    ranked_solutions = ranker.rank()
    best_solution = ranked_solutions[0]
    
    print("✅ TOPSIS ranking complete!")
    print(f"   Best solution (TOPSIS score: {best_solution['topsis_score']:.4f}):")
    print(f"      Technology: {best_solution['electrolyzer_type']} + "
          f"{best_solution['fuel_cell_type']} + {best_solution['battery_type']}")
    print(f"      Battery: {best_solution['battery_capacity_kwh']:.2f} kWh")
    print(f"      Electrolyzer: {best_solution['electrolyzer_power_kw']:.2f} kW")
    print(f"      Fuel Cell: {best_solution['fuel_cell_power_kw']:.2f} kW")
    print(f"      H₂ Tank: {best_solution['h2_tank_capacity_kg']:.2f} kg")
    print(f"      Total Cost: ₹{best_solution['total_cost_eur']*85:,.0f} INR")
    print(f"      CO₂ Emissions: {best_solution['co2_emissions_kg']:.2f} kg/day")
    print(f"      Grid Import: {best_solution['grid_import_kwh']:.2f} kWh/day")
    
    ranker.save_results('output/ranked_solutions.json')
    ranker.save_ranking_summary('output/ranking_summary.txt')
    
    # ========== STEP 7: HOURLY OPERATION SIMULATION ==========
    print("\n" + "="*80)
    print("STEP 7: DETAILED 24-HOUR OPERATION SIMULATION")
    print("="*80)
    
    simulator = OperationSimulator(
        solution=best_solution,
        power_forecast=power_forecast,
        load_kw=user_config['avg_load_kw']
    )
    
    print("⚙️ Simulating hour-by-hour operation...")
    hourly_data = simulator.simulate()
    
    # Calculate key metrics
    stats = simulator.get_summary_statistics()
    self_sufficiency = stats['performance']['self_sufficiency_pct']
    
    print("✅ Simulation complete!")
    print(f"   Self-sufficiency: {self_sufficiency:.1f}%")
    print(f"   Total generation: {stats['energy']['total_generation_kwh']:.2f} kWh")
    print(f"   Grid import: {stats['energy']['grid_import_kwh']:.2f} kWh")
    print(f"   Grid export: {stats['energy']['grid_export_kwh']:.2f} kWh")
    
    simulator.save_results('output/hourly_operation.csv')
    
    # ========== STEP 8: RESULTS VISUALIZATION & REPORTING ==========
    print("\n" + "="*80)
    print("STEP 8: RESULTS VISUALIZATION & REPORTING")
    print("="*80)
    
    visualizer = ResultsVisualizer(
        solution=best_solution,
        hourly_data=hourly_data,
        power_forecast=power_forecast,
        user_config=user_config
    )
    
    print("📊 Generating visualizations and reports...")
    visualizer.generate_all_visualizations()
    
    print("✅ All visualizations and reports created!")
    
    # ========== FINAL SUMMARY ==========
    print("\n" + "="*80)
    print("🎉 OPTIMIZATION COMPLETE!")
    print("="*80)
    print("\n📁 OUTPUT FILES GENERATED (Check output/ directory):")
    print("   1. user_config.json - Your input configuration")
    print("   2. weather_forecast.json - 24-hour weather prediction")
    print("   3. power_forecast.json - Power generation forecast")
    print("   4. pareto_solutions.json - 100 Pareto-optimal solutions")
    print("   5. ranked_solutions.json - TOPSIS ranked solutions")
    print("   6. ranking_summary.txt - Top 10 solutions summary")
    print("   7. hourly_operation.csv - 24-hour operation data")
    print("   8. power_profile.png - Power generation vs load")
    print("   9. battery_operation.png - Battery SOC and power")
    print("   10. hydrogen_system.png - H₂ production/consumption")
    print("   11. grid_interaction.png - Grid import/export")
    print("   12. energy_balance.png - Energy pie charts")
    print("   13. component_utilization.png - Equipment utilization")
    print("   14. cost_breakdown.png - Cost distribution")
    print("   15. complete_dashboard.png - ⭐ ALL-IN-ONE DASHBOARD ⭐")
    print("   16. operation_report.txt - Detailed text report")
    print("   17. executive_summary.json - JSON summary")
    
    print("\n📊 BEST SYSTEM CONFIGURATION:")
    print(f"   Technology: {best_solution['electrolyzer_type']} Electrolyzer + "
          f"{best_solution['fuel_cell_type']} Fuel Cell + {best_solution['battery_type']} Battery")
    print(f"   Battery Capacity: {best_solution['battery_capacity_kwh']:.2f} kWh")
    print(f"   Electrolyzer Power: {best_solution['electrolyzer_power_kw']:.2f} kW")
    print(f"   Fuel Cell Power: {best_solution['fuel_cell_power_kw']:.2f} kW")
    print(f"   H₂ Tank Capacity: {best_solution['h2_tank_capacity_kg']:.2f} kg")
    
    print("\n💰 ECONOMIC & ENVIRONMENTAL PERFORMANCE:")
    print(f"   Total Cost: ₹{best_solution['total_cost_eur']*85:,.0f} INR (€{best_solution['total_cost_eur']:,.0f})")
    print(f"   CO₂ Emissions: {best_solution['co2_emissions_kg']:.2f} kg/day")
    print(f"   Grid Import: {best_solution['grid_import_kwh']:.2f} kWh/day")
    print(f"   Self-Sufficiency: {self_sufficiency:.1f}%")
    print(f"   TOPSIS Score: {best_solution['topsis_score']:.4f} (higher is better)")
    
    print("\n" + "="*80)
    print("✨ VIEW RESULTS: Open output/complete_dashboard.png for visual overview!")
    print("="*80)
    print()
    
    return {
        'user_config': user_config,
        'weather_forecast': weather_forecast,
        'power_forecast': power_forecast,
        'best_solution': best_solution,
        'hourly_data': hourly_data,
        'self_sufficiency': self_sufficiency
    }


if __name__ == "__main__":
    try:
        results = main()
        print("\n✅ Pipeline executed successfully!")
        sys.exit(0)
    except KeyboardInterrupt:
        print("\n\n⚠️ Execution interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
