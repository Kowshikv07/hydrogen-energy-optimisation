"""
Complete 5-Layer Hydrogen Microgrid Optimization Pipeline
Integrates: Layer 1 (Preprocessing) → Layer 2 (LSTM) → Layer 3 (NSGA-II) → Layer 4 (TOPSIS) → Layer 5 (Visualization)
"""

import numpy as np
import pandas as pd
import json
import torch
import torch.nn as nn
import pickle
from pathlib import Path
from datetime import datetime
import sys

# Import optimization layers
from backup.layer3_nsga2_optimization import NSGAIIOptimizer

print("="*80)
print("🚀 HYDROGEN MICROGRID OPTIMIZATION - COMPLETE PIPELINE")
print("="*80)
print("\n5-Layer Architecture:")
print("  Layer 1: Data Preprocessing ✓ (Already done)")
print("  Layer 2: LSTM Weather Forecasting → Power Generation")
print("  Layer 3: NSGA-II Multi-Objective Optimization (18 tech combinations)")
print("  Layer 4: TOPSIS Multi-Criteria Decision Making")
print("  Layer 5: Detailed Operation Analysis & Visualization")
print("="*80)

# ============================================================================
# LAYER 2: LSTM WEATHER FORECASTING
# ============================================================================

print("\n" + "="*80)
print("📊 LAYER 2: LSTM WEATHER FORECASTING")
print("="*80)

class WeatherLSTM(nn.Module):
    """Weather LSTM model architecture"""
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

def load_lstm_model():
    """Load trained LSTM model and scalers"""
    print("\n🔧 Loading LSTM model...")
    
    model_path = Path('model/weather_lstm_model.pth')
    scaler_X_path = Path('model/weather_scaler_X.pkl')
    scaler_y_path = Path('model/weather_scaler_y.pkl')
    config_path = Path('model/weather_lstm_config.json')
    
    # Check files
    if not all([model_path.exists(), scaler_X_path.exists(), scaler_y_path.exists(), config_path.exists()]):
        print("   ❌ LSTM model files missing! Please train the model first.")
        print("   Run: python model/lstm.py or execute lstm copy.ipynb")
        sys.exit(1)
    
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Load scalers
    with open(scaler_X_path, 'rb') as f:
        scaler_X = pickle.load(f)
    with open(scaler_y_path, 'rb') as f:
        scaler_y = pickle.load(f)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(model_path, map_location=device)
    model_config = checkpoint['model_config']
    
    model = WeatherLSTM(
        input_size=model_config['input_size'],
        hidden_sizes=model_config['hidden_sizes'],
        output_size=model_config['output_size'],
        n_weather_features=model_config['n_weather_features'],
        dropout_rate=model_config['dropout_rate']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"   ✅ Model loaded: {config['model_name']}")
    print(f"   ✅ Trained epochs: {config['epochs_trained']}")
    print(f"   ✅ Power RMSE: {config['power_metrics']['rmse']:.2f} kW")
    print(f"   ✅ Power MAE: {config['power_metrics']['mae']:.2f} kW")
    
    return model, scaler_X, scaler_y, config, device

def forecast_power_generation(model, scaler_X, scaler_y, config, device):
    """Generate 24-hour power forecast using LSTM"""
    print("\n⚡ Generating 24-hour power forecast...")
    
    # Load latest data
    data_path = Path('data/preprocessed_power_data.csv')
    df = pd.read_csv(data_path)
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    input_features = config['input_features']
    weather_features = config['weather_features']
    
    # Use last 168 hours for prediction
    test_sample = df[input_features].iloc[-168:].values
    test_sample = test_sample.reshape(1, 168, len(input_features))
    
    # Scale and predict
    test_sample_scaled = scaler_X.transform(test_sample.reshape(-1, len(input_features))).reshape(1, 168, len(input_features))
    
    with torch.no_grad():
        test_tensor = torch.FloatTensor(test_sample_scaled).to(device)
        weather_pred_scaled = model(test_tensor).cpu().numpy()
    
    # Inverse transform
    weather_pred = scaler_y.inverse_transform(
        weather_pred_scaled.reshape(-1, len(weather_features))
    ).reshape(1, 24, len(weather_features))
    
    # Convert weather to power
    def weather_to_power(weather_forecast):
        feature_idx = {name: i for i, name in enumerate(weather_features)}
        
        solar_irradiance = weather_forecast[:, :, feature_idx['ALLSKY_SFC_SW_DWN']]
        wind_speed_10m = weather_forecast[:, :, feature_idx['WS10M']]
        
        # Solar power
        solar_power = solar_irradiance * 0.20 * 1000 / 1000
        solar_power = np.clip(solar_power, 0, None)  # No negative solar
        
        # Wind power
        wind_power = 0.5 * 1.225 * 78.5 * (wind_speed_10m ** 3) * 0.35 / 1000
        wind_power = np.clip(wind_power, 0, 50)
        
        total_power = solar_power + wind_power
        return total_power, solar_power, wind_power
    
    power_forecast, solar_forecast, wind_forecast = weather_to_power(weather_pred)
    
    print(f"   ✅ 24-hour forecast generated")
    print(f"   📊 Average total power: {power_forecast[0].mean():.2f} kW")
    print(f"   ☀️ Average solar power: {solar_forecast[0].mean():.2f} kW")
    print(f"   💨 Average wind power: {wind_forecast[0].mean():.2f} kW")
    print(f"   📈 Peak power: {power_forecast[0].max():.2f} kW")
    
    return power_forecast[0], solar_forecast[0], wind_forecast[0]

# ============================================================================
# LAYER 3: NSGA-II OPTIMIZATION
# ============================================================================

def run_nsga2_optimization(power_forecast):
    """Run NSGA-II optimization with LSTM forecast"""
    print("\n" + "="*80)
    print("🧬 LAYER 3: NSGA-II MULTI-OBJECTIVE OPTIMIZATION")
    print("="*80)
    
    print("\n📂 Loading system configuration...")
    
    # Load system config
    with open('data/system_config.json', 'r') as f:
        system_config = json.load(f)
    
    print(f"   ✅ Configuration loaded: {system_config['metadata']['config_name']}")
    print(f"   ✅ Technology combinations: {system_config['metadata']['total_combinations']}")
    print(f"   ✅ Electrolyzers: {system_config['metadata']['electrolyzer_options']}")
    print(f"   ✅ Fuel cells: {system_config['metadata']['fuel_cell_options']}")
    print(f"   ✅ Batteries: {system_config['metadata']['battery_options']}")
    
    # Prepare forecast data for optimization
    forecast_data = {
        'hourly_data': {
            'hours': list(range(24)),
            'total_generation_kw': power_forecast.tolist(),
            'load_kw': [30.0] * 24  # Example load profile (30 kW constant)
        }
    }
    
    # Prepare equipment specs
    equipment_specs = {
        'AEL': system_config['electrolyzer_options']['AEL'],
        'PEMEC': system_config['electrolyzer_options']['PEMEC'],
        'Other_EL': system_config['electrolyzer_options']['Other_EL'],
        'PEMFC': system_config['fuel_cell_options']['PEMFC'],
        'SOFC': system_config['fuel_cell_options']['SOFC'],
        'Other_FC': system_config['fuel_cell_options']['Other_FC'],
        'LI_BATTERY': system_config['battery_options']['LI_BATTERY'],
        'FLOW_BATTERY': system_config['battery_options']['FLOW_BATTERY'],
        'H2_TANK': {
            'capex_eur_per_kg': system_config['h2_storage']['capex_eur_per_kg'],
            'opex_percent': system_config['h2_storage']['opex_percent'],
            'h2_energy_density': system_config['constants']['lhv_kwh_per_kg']
        },
        'ECONOMIC': {
            'grid_import_price': system_config['grid']['import_price_eur_per_kwh'],
            'grid_export_price': system_config['grid']['export_price_eur_per_kwh'],
            'co2_emission_factor': system_config['grid']['co2_emission_kg_per_kwh'],
            'eur_to_inr': 85.0,
            'project_lifetime': 20
        }
    }
    
    # Initialize optimizer
    print("\n⚙️ Setting up NSGA-II optimization...")
    optimizer = NSGAIIOptimizer()
    optimizer.setup_optimization(forecast_data, equipment_specs)
    
    # Run optimization
    print("\n🚀 Running NSGA-II optimization...")
    print("   🎯 Objectives: Minimize Cost, CO2 Emissions, Grid Dependence")
    print("   🔧 Decision variables: 7 (Battery, Electrolyzer, FC, H2 Tank + 3 Types)")
    print("   🧬 Population: 100 individuals")
    print("   🔄 Generations: 50")
    
    results = optimizer.run_optimization(n_generations=50)
    
    # Format results
    formatted_results = optimizer.format_optimization_results()
    
    # Save results
    output_path = 'output/layer3_nsga2_results.json'
    Path('output').mkdir(exist_ok=True)
    optimizer.save_results(formatted_results, output_path)
    
    return formatted_results

# ============================================================================
# LAYER 4: TOPSIS DECISION MAKING
# ============================================================================

def run_topsis_decision_making(nsga2_results):
    """Run TOPSIS to select best solution"""
    print("\n" + "="*80)
    print("🎯 LAYER 4: TOPSIS MULTI-CRITERIA DECISION MAKING")
    print("="*80)
    
    print("\n📊 Analyzing Pareto solutions...")
    solutions = nsga2_results['solutions']
    
    if len(solutions) == 0:
        print("   ❌ No solutions to analyze!")
        return None
    
    # Extract objectives
    objectives = np.array([[s['objectives']['total_cost_eur'],
                           s['objectives']['co2_emissions_kg'],
                           s['objectives']['grid_dependence_kwh']] for s in solutions])
    
    print(f"   ✅ Evaluating {len(solutions)} Pareto-optimal solutions")
    
    # Normalize objectives (minimize all)
    norm_objectives = objectives.copy()
    for i in range(3):
        min_val = objectives[:, i].min()
        max_val = objectives[:, i].max()
        if max_val > min_val:
            norm_objectives[:, i] = (objectives[:, i] - min_val) / (max_val - min_val)
    
    # Weights (example: equal importance)
    weights = np.array([0.4, 0.3, 0.3])  # Cost 40%, Emissions 30%, Grid 30%
    
    print(f"\n⚖️ Decision criteria weights:")
    print(f"   💰 Cost: {weights[0]*100:.0f}%")
    print(f"   🌱 Emissions: {weights[1]*100:.0f}%")
    print(f"   ⚡ Grid Dependence: {weights[2]*100:.0f}%")
    
    # Weighted normalized matrix
    weighted = norm_objectives * weights
    
    # Ideal and negative-ideal solutions
    ideal = weighted.min(axis=0)  # Best (minimum) for each criterion
    negative_ideal = weighted.max(axis=0)  # Worst (maximum)
    
    # Calculate distances
    dist_ideal = np.sqrt(np.sum((weighted - ideal)**2, axis=1))
    dist_negative = np.sqrt(np.sum((weighted - negative_ideal)**2, axis=1))
    
    # TOPSIS scores
    topsis_scores = dist_negative / (dist_ideal + dist_negative)
    
    # Rank solutions
    ranked_indices = np.argsort(topsis_scores)[::-1]  # Descending order
    
    print(f"\n🏆 TOP 5 SOLUTIONS:")
    print("-"*80)
    
    for rank, idx in enumerate(ranked_indices[:5], 1):
        sol = solutions[idx]
        dv = sol['decision_variables']
        obj = sol['objectives']
        score = topsis_scores[idx]
        
        print(f"\nRank {rank}: Solution #{idx} (TOPSIS Score: {score:.4f})")
        print(f"   Technology Configuration:")
        print(f"      Electrolyzer: {dv['electrolyzer_type']} ({dv['electrolyzer_power_kw']:.1f} kW)")
        print(f"      Fuel Cell: {dv['fuel_cell_type']} ({dv['fuel_cell_power_kw']:.1f} kW)")
        print(f"      Battery: {dv['battery_type']} ({dv['battery_capacity_kwh']:.1f} kWh)")
        print(f"      H2 Tank: {dv['h2_tank_capacity_kg']:.1f} kg")
        print(f"   Performance:")
        print(f"      Total Cost: ₹{obj['total_cost_eur']*85:,.0f} INR (€{obj['total_cost_eur']:,.0f})")
        print(f"      CO2 Emissions: {obj['co2_emissions_kg']:.2f} kg")
        print(f"      Grid Import: {obj['grid_dependence_kwh']:.2f} kWh")
    
    # Save TOPSIS results
    topsis_results = {
        'timestamp': datetime.now().isoformat(),
        'weights': {'cost': weights[0], 'emissions': weights[1], 'grid': weights[2]},
        'ranked_solutions': []
    }
    
    for rank, idx in enumerate(ranked_indices, 1):
        sol = solutions[idx].copy()
        sol['topsis_score'] = float(topsis_scores[idx])
        sol['rank'] = rank
        topsis_results['ranked_solutions'].append(sol)
    
    output_path = 'output/layer4_topsis_results.json'
    with open(output_path, 'w') as f:
        json.dump(topsis_results, f, indent=2)
    
    print(f"\n💾 TOPSIS results saved to {output_path}")
    
    return topsis_results

# ============================================================================
# LAYER 5: DETAILED OPERATION ANALYSIS & VISUALIZATION
# ============================================================================

def run_detailed_operation_analysis(power_forecast, topsis_results):
    """Run detailed hour-by-hour operation analysis"""
    print("\n" + "="*80)
    print("📊 LAYER 5: DETAILED OPERATION ANALYSIS & VISUALIZATION")
    print("="*80)
    
    from layer5_visualization import (
        simulate_hourly_operation,
        create_operation_visualizations,
        generate_operation_report,
        save_hourly_data_csv
    )
    
    # Get best solution
    best_solution = topsis_results['ranked_solutions'][0]
    
    print("\n🔬 Simulating hour-by-hour microgrid operation...")
    df_hourly = simulate_hourly_operation(best_solution, power_forecast)
    
    print(f"   ✅ 24-hour operation simulated")
    print(f"   📊 Tracked {len(df_hourly)} hourly states")
    
    # Generate visualizations
    print("\n📈 Creating operation visualizations...")
    create_operation_visualizations(df_hourly, best_solution, 'output')
    
    # Generate detailed report
    print("\n📝 Generating detailed operation report...")
    generate_operation_report(df_hourly, best_solution, 'output')
    
    # Save CSV data
    print("\n💾 Saving hourly data to CSV...")
    save_hourly_data_csv(df_hourly, 'output')
    
    # Print summary table
    print("\n" + "="*80)
    print("📊 HOURLY OPERATION SUMMARY (First 12 Hours)")
    print("="*80)
    print(f"\n{'Hour':<6} {'Gen':<8} {'Bat':<12} {'H2 Tank':<12} {'Electro':<10} {'FC':<10} {'Grid':<12}")
    print(f"{'':6} {'(kW)':<8} {'SOC %':<12} {'Level %':<12} {'(kW)':<10} {'(kW)':<10} {'(kW)':<12}")
    print("-"*80)
    
    for _, row in df_hourly.head(12).iterrows():
        hour = int(row['hour'])
        gen = row['generation_kw']
        bat_soc = row['battery_soc_percent']
        h2_level = row['h2_storage_percent']
        electro = row['electrolyzer_power_kw']
        fc = row['fuel_cell_power_kw']
        
        if row['grid_import_kw'] > 0:
            grid_str = f"Import {row['grid_import_kw']:.1f}"
        elif row['grid_export_kw'] > 0:
            grid_str = f"Export {row['grid_export_kw']:.1f}"
        else:
            grid_str = "---"
        
        print(f"{hour:02d}:00  {gen:6.1f}  {bat_soc:6.1f}%      {h2_level:6.1f}%      "
              f"{electro:6.2f}    {fc:6.2f}    {grid_str:<12}")
    
    print("\n   ... (See full 24-hour report in output/hourly_operation_report.txt)")
    
    return df_hourly

# ============================================================================
# MAIN PIPELINE EXECUTION
# ============================================================================

def main():
    """Execute complete 5-layer pipeline"""
    
    try:
        # Layer 2: LSTM Forecasting
        model, scaler_X, scaler_y, config, device = load_lstm_model()
        power_forecast, solar_forecast, wind_forecast = forecast_power_generation(
            model, scaler_X, scaler_y, config, device
        )
        
        # Layer 3: NSGA-II Optimization
        nsga2_results = run_nsga2_optimization(power_forecast)
        
        # Layer 4: TOPSIS Decision Making
        topsis_results = run_topsis_decision_making(nsga2_results)
        
        # Layer 5: Detailed Operation Analysis
        df_hourly = run_detailed_operation_analysis(power_forecast, topsis_results)
        
        # Final summary
        print("\n" + "="*80)
        print("✅ COMPLETE PIPELINE EXECUTION SUCCESSFUL!")
        print("="*80)
        print("\n📁 Output Files Generated:")
        print("   ✓ output/layer3_nsga2_results.json - Pareto-optimal solutions")
        print("   ✓ output/layer4_topsis_results.json - Ranked solutions")
        print("   ✓ output/hourly_operation_dashboard.png - Visual dashboard")
        print("   ✓ output/hourly_operation_report.txt - Detailed text report")
        print("   ✓ output/hourly_operation_data.csv - Raw hourly data")
        
        best_solution = topsis_results['ranked_solutions'][0]
        print(f"\n🏆 RECOMMENDED SOLUTION:")
        print(f"   Configuration: {best_solution['decision_variables']['electrolyzer_type']} + "
              f"{best_solution['decision_variables']['fuel_cell_type']} + "
              f"{best_solution['decision_variables']['battery_type']}")
        print(f"   TOPSIS Score: {best_solution['topsis_score']:.4f}")
        print(f"   Total Cost: ₹{best_solution['objectives']['total_cost_eur']*85:,.0f} INR")
        print(f"   CO2 Emissions: {best_solution['objectives']['co2_emissions_kg']:.2f} kg")
        print(f"   Self-Sufficiency: {((1 - df_hourly['grid_import_kw'].sum() / df_hourly['load_kw'].sum()) * 100):.1f}%")
        
        print("\n" + "="*80)
        
    except Exception as e:
        print(f"\n❌ Pipeline execution failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
