"""
Layer 5: Detailed Hour-by-Hour Operation Analysis & Visualization
Shows complete microgrid operation for 24 hours with the best solution
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

def simulate_hourly_operation(solution, power_forecast):
    """
    Simulate hour-by-hour microgrid operation for 24 hours
    Returns detailed state tracking for each hour
    """
    
    # Extract decision variables
    dv = solution['decision_variables']
    battery_capacity = dv['battery_capacity_kwh']
    electrolyzer_power = dv['electrolyzer_power_kw']
    fuel_cell_power = dv['fuel_cell_power_kw']
    h2_tank_capacity = dv['h2_tank_capacity_kg']
    
    # Load equipment specs
    with open('data/system_config.json', 'r') as f:
        config = json.load(f)
    
    electro_specs = config['electrolyzer_options'][dv['electrolyzer_type']]
    fc_specs = config['fuel_cell_options'][dv['fuel_cell_type']]
    battery_specs = config['battery_options'][dv['battery_type']]
    
    # Constants
    H2_LHV = 33.33  # kWh/kg
    LOAD_KW = 30.0  # Constant load
    
    # Initialize state variables
    battery_soc = 0.5 * battery_capacity  # Start at 50% SOC
    h2_storage = 0.3 * h2_tank_capacity  # Start at 30% full
    
    # Track hourly states
    hourly_data = []
    
    for hour in range(24):
        generation = power_forecast[hour]
        net_power = generation - LOAD_KW
        
        # Initialize hour state
        hour_state = {
            'hour': hour,
            'generation_kw': generation,
            'load_kw': LOAD_KW,
            'net_power_kw': net_power,
            'battery_soc_start_kwh': battery_soc,
            'h2_storage_start_kg': h2_storage,
        }
        
        # Decision logic
        if net_power > 0:  # Surplus power
            # Priority 1: Charge battery if not full
            if battery_soc < 0.95 * battery_capacity:
                charge_power = min(net_power, battery_capacity * 0.5, 
                                 (0.95 * battery_capacity - battery_soc))
                battery_soc += charge_power * battery_specs['round_trip_efficiency']
                net_power -= charge_power
                hour_state['battery_charge_kw'] = charge_power
                hour_state['battery_action'] = 'CHARGING'
            else:
                hour_state['battery_charge_kw'] = 0
                hour_state['battery_action'] = 'FULL'
            
            # Priority 2: Produce hydrogen if tank not full and enough power
            if net_power > 0 and h2_storage < 0.95 * h2_tank_capacity:
                electro_power_used = min(net_power, electrolyzer_power)
                h2_produced = (electro_power_used * electro_specs['efficiency']) / H2_LHV
                h2_storage += h2_produced
                net_power -= electro_power_used
                hour_state['electrolyzer_power_kw'] = electro_power_used
                hour_state['h2_produced_kg'] = h2_produced
                hour_state['electrolyzer_action'] = 'PRODUCING'
            else:
                hour_state['electrolyzer_power_kw'] = 0
                hour_state['h2_produced_kg'] = 0
                hour_state['electrolyzer_action'] = 'OFF' if net_power > 0 else 'IDLE'
            
            # Priority 3: Export excess to grid
            if net_power > 0:
                hour_state['grid_export_kw'] = net_power
                hour_state['grid_action'] = 'EXPORTING'
            else:
                hour_state['grid_export_kw'] = 0
                hour_state['grid_action'] = 'IDLE'
            
            hour_state['fuel_cell_power_kw'] = 0
            hour_state['h2_consumed_kg'] = 0
            hour_state['fuel_cell_action'] = 'OFF'
            hour_state['grid_import_kw'] = 0
            hour_state['battery_discharge_kw'] = 0
            
        else:  # Deficit power (net_power < 0)
            deficit = abs(net_power)
            
            # Priority 1: Use battery if available
            if battery_soc > 0.1 * battery_capacity:
                discharge_power = min(deficit, battery_capacity * 0.5, 
                                    (battery_soc - 0.1 * battery_capacity) / battery_specs['round_trip_efficiency'])
                battery_soc -= discharge_power / battery_specs['round_trip_efficiency']
                deficit -= discharge_power
                hour_state['battery_discharge_kw'] = discharge_power
                hour_state['battery_action'] = 'DISCHARGING'
            else:
                hour_state['battery_discharge_kw'] = 0
                hour_state['battery_action'] = 'EMPTY'
            
            # Priority 2: Use fuel cell if H2 available
            if deficit > 0 and h2_storage > 0.05 * h2_tank_capacity:
                fc_power_output = min(deficit, fuel_cell_power)
                h2_needed = fc_power_output / (fc_specs['efficiency'] * H2_LHV)
                
                if h2_storage >= h2_needed:
                    h2_storage -= h2_needed
                    deficit -= fc_power_output
                    hour_state['fuel_cell_power_kw'] = fc_power_output
                    hour_state['h2_consumed_kg'] = h2_needed
                    hour_state['fuel_cell_action'] = 'GENERATING'
                else:
                    # Use available H2
                    h2_available = h2_storage - 0.05 * h2_tank_capacity
                    fc_power_output = h2_available * fc_specs['efficiency'] * H2_LHV
                    h2_storage = 0.05 * h2_tank_capacity
                    deficit -= fc_power_output
                    hour_state['fuel_cell_power_kw'] = fc_power_output
                    hour_state['h2_consumed_kg'] = h2_available
                    hour_state['fuel_cell_action'] = 'GENERATING (H2 LOW)'
            else:
                hour_state['fuel_cell_power_kw'] = 0
                hour_state['h2_consumed_kg'] = 0
                hour_state['fuel_cell_action'] = 'OFF (NO H2)' if deficit > 0 else 'OFF'
            
            # Priority 3: Import from grid
            if deficit > 0:
                hour_state['grid_import_kw'] = deficit
                hour_state['grid_action'] = 'IMPORTING'
            else:
                hour_state['grid_import_kw'] = 0
                hour_state['grid_action'] = 'IDLE'
            
            hour_state['electrolyzer_power_kw'] = 0
            hour_state['h2_produced_kg'] = 0
            hour_state['electrolyzer_action'] = 'OFF'
            hour_state['grid_export_kw'] = 0
            hour_state['battery_charge_kw'] = 0
        
        # End state
        hour_state['battery_soc_end_kwh'] = battery_soc
        hour_state['h2_storage_end_kg'] = h2_storage
        hour_state['battery_soc_percent'] = (battery_soc / battery_capacity) * 100
        hour_state['h2_storage_percent'] = (h2_storage / h2_tank_capacity) * 100
        
        hourly_data.append(hour_state)
    
    return pd.DataFrame(hourly_data)


def create_operation_visualizations(df_hourly, solution, output_dir='output'):
    """Create comprehensive visualizations of microgrid operation"""
    
    Path(output_dir).mkdir(exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (16, 12)
    
    # Create comprehensive dashboard
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(4, 2, hspace=0.3, wspace=0.3)
    
    hours = df_hourly['hour'].values
    
    # Plot 1: Power Flow
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(hours, df_hourly['generation_kw'], 'o-', label='Generation', linewidth=2, markersize=6, color='gold')
    ax1.plot(hours, df_hourly['load_kw'], 's-', label='Load', linewidth=2, markersize=6, color='red')
    ax1.fill_between(hours, 0, df_hourly['generation_kw'], alpha=0.3, color='gold')
    ax1.axhline(y=30, color='red', linestyle='--', alpha=0.5, linewidth=1)
    ax1.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Power (kW)', fontsize=12, fontweight='bold')
    ax1.set_title('Power Generation vs Load (24 Hours)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(range(0, 24, 2))
    
    # Plot 2: Battery Operation
    ax2 = fig.add_subplot(gs[1, 0])
    ax2_twin = ax2.twinx()
    
    charge = df_hourly['battery_charge_kw'].fillna(0)
    discharge = -df_hourly['battery_discharge_kw'].fillna(0)
    colors = ['green' if c > 0 else 'orange' if d < 0 else 'gray' 
              for c, d in zip(charge, discharge)]
    
    bars = ax2.bar(hours, charge + discharge, color=colors, alpha=0.7, label='Charge/Discharge')
    ax2_twin.plot(hours, df_hourly['battery_soc_percent'], 'b-o', linewidth=2, markersize=5, label='SOC %')
    
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_xlabel('Hour', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Power (kW)', fontsize=11, fontweight='bold', color='black')
    ax2_twin.set_ylabel('State of Charge (%)', fontsize=11, fontweight='bold', color='blue')
    ax2.set_title('Battery Operation', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(range(0, 24, 3))
    ax2_twin.set_ylim([0, 100])
    
    # Plot 3: Hydrogen System
    ax3 = fig.add_subplot(gs[1, 1])
    ax3_twin = ax3.twinx()
    
    ax3.bar(hours, df_hourly['h2_produced_kg'], color='green', alpha=0.7, label='H₂ Produced')
    ax3.bar(hours, -df_hourly['h2_consumed_kg'], color='red', alpha=0.7, label='H₂ Consumed')
    ax3_twin.plot(hours, df_hourly['h2_storage_percent'], 'purple', linewidth=2, marker='s', markersize=5, label='H₂ Tank %')
    
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax3.set_xlabel('Hour', fontsize=11, fontweight='bold')
    ax3.set_ylabel('H₂ Flow (kg/h)', fontsize=11, fontweight='bold')
    ax3_twin.set_ylabel('Tank Level (%)', fontsize=11, fontweight='bold', color='purple')
    ax3.set_title('Hydrogen Production & Storage', fontsize=12, fontweight='bold')
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(range(0, 24, 3))
    ax3_twin.set_ylim([0, 100])
    
    # Plot 4: Grid Interaction
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.bar(hours, df_hourly['grid_export_kw'], color='green', alpha=0.7, label='Export to Grid')
    ax4.bar(hours, -df_hourly['grid_import_kw'], color='red', alpha=0.7, label='Import from Grid')
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax4.set_xlabel('Hour', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Power (kW)', fontsize=11, fontweight='bold')
    ax4.set_title('Grid Interaction', fontsize=12, fontweight='bold')
    ax4.legend(loc='upper right', fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(range(0, 24, 3))
    
    # Plot 5: Component Utilization
    ax5 = fig.add_subplot(gs[2, 1])
    
    electro_util = (df_hourly['electrolyzer_power_kw'] / solution['decision_variables']['electrolyzer_power_kw'] * 100).fillna(0)
    fc_util = (df_hourly['fuel_cell_power_kw'] / solution['decision_variables']['fuel_cell_power_kw'] * 100).fillna(0)
    
    ax5.plot(hours, electro_util, 'g-o', linewidth=2, markersize=5, label='Electrolyzer')
    ax5.plot(hours, fc_util, 'r-s', linewidth=2, markersize=5, label='Fuel Cell')
    ax5.set_xlabel('Hour', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Utilization (%)', fontsize=11, fontweight='bold')
    ax5.set_title('Equipment Utilization', fontsize=12, fontweight='bold')
    ax5.legend(loc='upper right', fontsize=10)
    ax5.grid(True, alpha=0.3)
    ax5.set_xticks(range(0, 24, 3))
    ax5.set_ylim([-5, 105])
    
    # Plot 6: Energy Balance Sankey-style
    ax6 = fig.add_subplot(gs[3, :])
    
    total_gen = df_hourly['generation_kw'].sum()
    total_load = df_hourly['load_kw'].sum()
    total_battery_in = df_hourly['battery_charge_kw'].sum()
    total_battery_out = df_hourly['battery_discharge_kw'].sum()
    total_electro = df_hourly['electrolyzer_power_kw'].sum()
    total_fc = df_hourly['fuel_cell_power_kw'].sum()
    total_export = df_hourly['grid_export_kw'].sum()
    total_import = df_hourly['grid_import_kw'].sum()
    
    categories = ['Generation', 'Battery\nCharge', 'Electrolyzer', 'Grid\nExport', 
                  'Load', 'Battery\nDischarge', 'Fuel Cell', 'Grid\nImport']
    values = [total_gen, total_battery_in, total_electro, total_export,
              total_load, total_battery_out, total_fc, total_import]
    colors_bar = ['gold', 'green', 'blue', 'lightgreen', 
                  'red', 'orange', 'purple', 'pink']
    
    bars = ax6.bar(categories, values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax6.axhline(y=total_load, color='red', linestyle='--', linewidth=2, label=f'Total Load: {total_load:.1f} kWh')
    
    for i, (bar, val) in enumerate(zip(bars, values)):
        if val > 0:
            ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                    f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax6.set_ylabel('Energy (kWh)', fontsize=12, fontweight='bold')
    ax6.set_title('24-Hour Energy Balance Summary', fontsize=14, fontweight='bold')
    ax6.legend(loc='upper right', fontsize=11)
    ax6.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=0, fontsize=10)
    
    # Add overall title
    dv = solution['decision_variables']
    fig.suptitle(
        f"Hydrogen Microgrid Operation - {dv['electrolyzer_type']} + {dv['fuel_cell_type']} + {dv['battery_type']}\n"
        f"Battery: {dv['battery_capacity_kwh']:.1f} kWh | Electrolyzer: {dv['electrolyzer_power_kw']:.1f} kW | "
        f"Fuel Cell: {dv['fuel_cell_power_kw']:.1f} kW | H₂ Tank: {dv['h2_tank_capacity_kg']:.1f} kg",
        fontsize=16, fontweight='bold', y=0.995
    )
    
    plt.savefig(f'{output_dir}/hourly_operation_dashboard.png', dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_dir}/hourly_operation_dashboard.png")
    
    return fig


def generate_operation_report(df_hourly, solution, output_dir='output'):
    """Generate detailed text report of hourly operation"""
    
    report_path = f'{output_dir}/hourly_operation_report.txt'
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*100 + "\n")
        f.write("HYDROGEN MICROGRID - DETAILED 24-HOUR OPERATION REPORT\n")
        f.write("="*100 + "\n\n")
        
        # System Configuration
        dv = solution['decision_variables']
        f.write("SYSTEM CONFIGURATION:\n")
        f.write("-" * 100 + "\n")
        f.write(f"Technology: {dv['electrolyzer_type']} Electrolyzer + {dv['fuel_cell_type']} Fuel Cell + {dv['battery_type']} Battery\n")
        f.write(f"Battery Capacity: {dv['battery_capacity_kwh']:.2f} kWh\n")
        f.write(f"Electrolyzer Power: {dv['electrolyzer_power_kw']:.2f} kW\n")
        f.write(f"Fuel Cell Power: {dv['fuel_cell_power_kw']:.2f} kW\n")
        f.write(f"H₂ Tank Capacity: {dv['h2_tank_capacity_kg']:.2f} kg\n\n")
        
        # Performance Metrics
        obj = solution['objectives']
        f.write("PERFORMANCE METRICS:\n")
        f.write("-" * 100 + "\n")
        f.write(f"Total Cost: ₹{obj['total_cost_eur']*85:,.0f} INR (€{obj['total_cost_eur']:,.0f})\n")
        f.write(f"CO₂ Emissions: {obj['co2_emissions_kg']:.2f} kg\n")
        f.write(f"Grid Import: {obj['grid_dependence_kwh']:.2f} kWh\n")
        f.write(f"TOPSIS Score: {solution['topsis_score']:.4f}\n\n")
        
        # Hourly Operation
        f.write("HOUR-BY-HOUR OPERATION:\n")
        f.write("="*100 + "\n\n")
        
        for _, row in df_hourly.iterrows():
            hour = int(row['hour'])
            f.write(f"⏰ HOUR {hour:02d}:00 - {hour+1:02d}:00\n")
            f.write("-" * 100 + "\n")
            f.write(f"  Generation: {row['generation_kw']:6.2f} kW  |  Load: {row['load_kw']:6.2f} kW  |  Net: {row['net_power_kw']:+7.2f} kW\n")
            f.write(f"\n  Component Actions:\n")
            f.write(f"    🔋 Battery:      {row['battery_action']:20s} | SOC: {row['battery_soc_percent']:5.1f}% ")
            f.write(f"({row['battery_soc_end_kwh']:5.1f}/{dv['battery_capacity_kwh']:.1f} kWh)\n")
            
            if row.get('battery_charge_kw', 0) > 0:
                f.write(f"                     Charging at {row['battery_charge_kw']:.2f} kW\n")
            elif row.get('battery_discharge_kw', 0) > 0:
                f.write(f"                     Discharging at {row['battery_discharge_kw']:.2f} kW\n")
            
            f.write(f"    ⚡ Electrolyzer: {row['electrolyzer_action']:20s} | Power: {row['electrolyzer_power_kw']:5.2f} kW | ")
            f.write(f"H₂ Produced: {row['h2_produced_kg']:.4f} kg\n")
            
            f.write(f"    🔥 Fuel Cell:    {row['fuel_cell_action']:20s} | Power: {row['fuel_cell_power_kw']:5.2f} kW | ")
            f.write(f"H₂ Consumed: {row['h2_consumed_kg']:.4f} kg\n")
            
            f.write(f"    💧 H₂ Tank:      Storage Level {row['h2_storage_percent']:5.1f}% ")
            f.write(f"({row['h2_storage_end_kg']:5.2f}/{dv['h2_tank_capacity_kg']:.1f} kg)\n")
            
            f.write(f"    🔌 Grid:         {row['grid_action']:20s} | ")
            if row.get('grid_export_kw', 0) > 0:
                f.write(f"Export: {row['grid_export_kw']:.2f} kW\n")
            elif row.get('grid_import_kw', 0) > 0:
                f.write(f"Import: {row['grid_import_kw']:.2f} kW\n")
            else:
                f.write(f"No interaction\n")
            
            f.write("\n")
        
        # Summary Statistics
        f.write("="*100 + "\n")
        f.write("24-HOUR SUMMARY STATISTICS:\n")
        f.write("="*100 + "\n\n")
        
        f.write(f"Total Generation:         {df_hourly['generation_kw'].sum():8.2f} kWh\n")
        f.write(f"Total Load:               {df_hourly['load_kw'].sum():8.2f} kWh\n")
        f.write(f"Peak Generation:          {df_hourly['generation_kw'].max():8.2f} kW\n")
        f.write(f"Average Generation:       {df_hourly['generation_kw'].mean():8.2f} kW\n\n")
        
        f.write(f"Battery Energy Stored:    {df_hourly['battery_charge_kw'].sum():8.2f} kWh\n")
        f.write(f"Battery Energy Released:  {df_hourly['battery_discharge_kw'].sum():8.2f} kWh\n")
        f.write(f"Battery Cycles:           {(df_hourly['battery_discharge_kw'].sum() / dv['battery_capacity_kwh']):8.4f}\n\n")
        
        f.write(f"H₂ Total Produced:        {df_hourly['h2_produced_kg'].sum():8.4f} kg\n")
        f.write(f"H₂ Total Consumed:        {df_hourly['h2_consumed_kg'].sum():8.4f} kg\n")
        f.write(f"H₂ Net Change:            {(df_hourly['h2_produced_kg'].sum() - df_hourly['h2_consumed_kg'].sum()):+8.4f} kg\n\n")
        
        f.write(f"Electrolyzer Hours Active: {(df_hourly['electrolyzer_power_kw'] > 0).sum():7d} hours\n")
        f.write(f"Fuel Cell Hours Active:    {(df_hourly['fuel_cell_power_kw'] > 0).sum():7d} hours\n\n")
        
        f.write(f"Grid Export:              {df_hourly['grid_export_kw'].sum():8.2f} kWh\n")
        f.write(f"Grid Import:              {df_hourly['grid_import_kw'].sum():8.2f} kWh\n")
        f.write(f"Grid Net:                 {(df_hourly['grid_export_kw'].sum() - df_hourly['grid_import_kw'].sum()):+8.2f} kWh\n")
        f.write(f"Self-Sufficiency:         {((1 - df_hourly['grid_import_kw'].sum() / df_hourly['load_kw'].sum()) * 100):6.2f}%\n\n")
        
        f.write("="*100 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*100 + "\n")
    
    print(f"   ✅ Saved: {report_path}")
    return report_path


def save_hourly_data_csv(df_hourly, output_dir='output'):
    """Save hourly data to CSV for further analysis"""
    csv_path = f'{output_dir}/hourly_operation_data.csv'
    df_hourly.to_csv(csv_path, index=False)
    print(f"   ✅ Saved: {csv_path}")
    return csv_path
