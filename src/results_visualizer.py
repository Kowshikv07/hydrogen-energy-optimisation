"""
Results Visualizer Module
==========================
Generates comprehensive visualizations and reports for microgrid operation results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, Any
import json


class ResultsVisualizer:
    """
    Creates visualizations and reports for microgrid operation results.
    """
    
    def __init__(self, solution: Dict, hourly_data: pd.DataFrame, 
                 power_forecast: Dict[str, np.ndarray], user_config: Dict):
        """
        Initialize visualizer with simulation results.
        
        Args:
            solution: Best solution from TOPSIS
            hourly_data: Hour-by-hour operation data
            power_forecast: 24-hour power forecast
            user_config: User configuration
        """
        self.solution = solution
        self.hourly_data = hourly_data
        self.power_forecast = power_forecast
        self.user_config = user_config
        
        # Set matplotlib style
        plt.style.use('seaborn-v0_8-darkgrid')
        
        print(f"📊 Results Visualizer initialized")
        print(f"   Ready to generate {self._count_plots()} visualizations")
    
    def _count_plots(self) -> int:
        """Count number of plots to generate."""
        return 8  # 7 individual plots + 1 dashboard
    
    def create_power_profile_plot(self, filepath: str = 'output/power_profile.png'):
        """Generate power generation and load profile plot."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        hours = self.hourly_data['hour']
        
        # Plot generation and load
        ax.plot(hours, self.hourly_data['solar_kw'], label='Solar', color='#FDB462', linewidth=2)
        ax.plot(hours, self.hourly_data['wind_kw'], label='Wind', color='#80B1D3', linewidth=2)
        ax.plot(hours, self.hourly_data['total_generation_kw'], label='Total Generation', 
               color='green', linewidth=2, linestyle='--')
        ax.plot(hours, self.hourly_data['load_kw'], label='Load', color='red', linewidth=2)
        
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('Power (kW)', fontsize=12)
        ax.set_title('24-Hour Power Generation and Load Profile', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 23)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Power profile saved: {filepath}")
    
    def create_battery_operation_plot(self, filepath: str = 'output/battery_operation.png'):
        """Generate battery state of charge and power plot."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        hours = self.hourly_data['hour']
        
        # SOC plot
        ax1.plot(hours, self.hourly_data['battery_soc_pct'], color='blue', linewidth=2)
        ax1.fill_between(hours, 0, self.hourly_data['battery_soc_pct'], alpha=0.3, color='blue')
        ax1.axhline(y=20, color='red', linestyle='--', label='Min SOC (20%)', alpha=0.7)
        ax1.axhline(y=80, color='green', linestyle='--', label='Max SOC (80%)', alpha=0.7)
        ax1.set_ylabel('State of Charge (%)', fontsize=12)
        ax1.set_title('Battery Operation', fontsize=14, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 100)
        
        # Power plot
        charging = self.hourly_data['battery_power_kw'].clip(lower=0)
        discharging = self.hourly_data['battery_power_kw'].clip(upper=0)
        
        ax2.bar(hours, charging, color='green', alpha=0.7, label='Charging')
        ax2.bar(hours, discharging, color='red', alpha=0.7, label='Discharging')
        ax2.set_xlabel('Hour of Day', fontsize=12)
        ax2.set_ylabel('Power (kW)', fontsize=12)
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(-0.5, 23.5)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Battery operation saved: {filepath}")
    
    def create_hydrogen_system_plot(self, filepath: str = 'output/hydrogen_system.png'):
        """Generate hydrogen system operation plot."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        hours = self.hourly_data['hour']
        
        # H2 level plot
        ax1.plot(hours, self.hourly_data['h2_level_pct'], color='purple', linewidth=2)
        ax1.fill_between(hours, 0, self.hourly_data['h2_level_pct'], alpha=0.3, color='purple')
        ax1.set_ylabel('H₂ Tank Level (%)', fontsize=12)
        ax1.set_title('Hydrogen System Operation', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 100)
        
        # Power plot
        ax2.bar(hours, self.hourly_data['electrolyzer_power_kw'], color='cyan', alpha=0.7, 
               label='Electrolyzer (H₂ production)')
        ax2.bar(hours, -self.hourly_data['fuel_cell_power_kw'], color='orange', alpha=0.7, 
               label='Fuel Cell (Power generation)')
        ax2.set_xlabel('Hour of Day', fontsize=12)
        ax2.set_ylabel('Power (kW)', fontsize=12)
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(-0.5, 23.5)
        ax2.axhline(y=0, color='black', linewidth=0.8)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Hydrogen system saved: {filepath}")
    
    def create_grid_interaction_plot(self, filepath: str = 'output/grid_interaction.png'):
        """Generate grid import/export plot."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        hours = self.hourly_data['hour']
        
        # Grid interaction
        ax.bar(hours, self.hourly_data['grid_import_kw'], color='red', alpha=0.7, label='Grid Import')
        ax.bar(hours, -self.hourly_data['grid_export_kw'], color='green', alpha=0.7, label='Grid Export')
        
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('Power (kW)', fontsize=12)
        ax.set_title('Grid Interaction Profile', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.5, 23.5)
        ax.axhline(y=0, color='black', linewidth=0.8)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Grid interaction saved: {filepath}")
    
    def create_energy_balance_plot(self, filepath: str = 'output/energy_balance.png'):
        """Generate energy balance pie chart."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Generation sources
        solar_energy = self.hourly_data['solar_kw'].sum()
        wind_energy = self.hourly_data['wind_kw'].sum()
        
        generation_data = [solar_energy, wind_energy]
        generation_labels = [f'Solar\n{solar_energy:.1f} kWh', f'Wind\n{wind_energy:.1f} kWh']
        colors1 = ['#FDB462', '#80B1D3']
        
        ax1.pie(generation_data, labels=generation_labels, autopct='%1.1f%%', 
               startangle=90, colors=colors1, textprops={'fontsize': 11})
        ax1.set_title('Energy Generation Sources', fontsize=13, fontweight='bold')
        
        # Energy consumption
        load_energy = self.hourly_data['load_kw'].sum()
        export_energy = self.hourly_data['grid_export_kw'].sum()
        battery_loss = abs(self.hourly_data[self.hourly_data['battery_power_kw'] < 0]['battery_power_kw'].sum() -
                          self.hourly_data[self.hourly_data['battery_power_kw'] > 0]['battery_power_kw'].sum())
        
        consumption_data = [load_energy, export_energy, battery_loss]
        consumption_labels = [f'Load\n{load_energy:.1f} kWh', 
                             f'Grid Export\n{export_energy:.1f} kWh',
                             f'Losses\n{battery_loss:.1f} kWh']
        colors2 = ['#FB8072', '#8DD3C7', '#BEBADA']
        
        ax2.pie(consumption_data, labels=consumption_labels, autopct='%1.1f%%',
               startangle=90, colors=colors2, textprops={'fontsize': 11})
        ax2.set_title('Energy Consumption', fontsize=13, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Energy balance saved: {filepath}")
    
    def create_utilization_plot(self, filepath: str = 'output/component_utilization.png'):
        """Generate component utilization bar chart."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Calculate utilizations
        battery_util = (self.hourly_data['battery_soc_pct'].mean() / 100) * 100
        h2_util = (self.hourly_data['h2_level_pct'].mean() / 100) * 100
        electro_util = (self.hourly_data['electrolyzer_power_kw'].sum() / 
                       (self.solution['electrolyzer_power_kw'] * 24)) * 100
        fc_util = (self.hourly_data['fuel_cell_power_kw'].sum() / 
                  (self.solution['fuel_cell_power_kw'] * 24)) * 100
        
        components = ['Battery\nAvg SOC', 'H₂ Tank\nAvg Level', 'Electrolyzer\nUtilization', 'Fuel Cell\nUtilization']
        utilizations = [battery_util, h2_util, electro_util, fc_util]
        colors = ['#8DD3C7', '#BEBADA', '#FB8072', '#FDB462']
        
        bars = ax.bar(components, utilizations, color=colors, alpha=0.7)
        
        # Add value labels on bars
        for bar, util in zip(bars, utilizations):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{util:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_ylabel('Utilization (%)', fontsize=12)
        ax.set_title('Component Utilization (24-hour average)', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Utilization plot saved: {filepath}")
    
    def create_cost_breakdown_plot(self, filepath: str = 'output/cost_breakdown.png'):
        """Generate cost breakdown chart using actual equipment specifications from system_config.json."""
        import json
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Load system config to get actual equipment specifications
        with open('data/system_config.json', 'r') as f:
            config = json.load(f)
        
        # Get technology-specific specifications based on the selected solution
        electro_type = self.solution['electrolyzer_type']
        fc_type = self.solution['fuel_cell_type']
        battery_type = self.solution['battery_type']
        
        electro_specs = config['electrolyzer_options'][electro_type]
        fc_specs = config['fuel_cell_options'][fc_type]
        battery_specs = config['battery_options'][battery_type]
        tank_specs = config['h2_storage']
        
        # Extract capacities from the optimized solution
        battery_cap = self.solution['battery_capacity_kwh']
        electro_power = self.solution['electrolyzer_power_kw']
        fc_power = self.solution['fuel_cell_power_kw']
        h2_cap = self.solution['h2_tank_capacity_kg']
        
        # Calculate base CAPEX using technology-specific costs from dataset
        battery_cost = battery_cap * battery_specs['capex_eur_per_kwh']
        electro_cost = electro_power * electro_specs['capex_eur_per_kw']
        fc_cost = fc_power * fc_specs['capex_eur_per_kw']
        h2_tank_cost = h2_cap * tank_specs['capex_eur_per_kg']
        
        # Apply scale factors based on system size (from optimization algorithm)
        total_capacity = battery_cap + electro_power + fc_power
        if total_capacity < 300:
            scale_factor = 1.0
            installation_factor = 1.15
        elif total_capacity < 600:
            scale_factor = 0.95
            installation_factor = 1.10
        else:
            scale_factor = 0.90
            installation_factor = 1.05
        
        adjustment = scale_factor * installation_factor
        
        # Apply adjustments to all components
        battery_cost *= adjustment
        electro_cost *= adjustment
        fc_cost *= adjustment
        h2_tank_cost *= adjustment
        
        # Calculate annual OPEX using technology-specific percentages from dataset
        battery_opex = battery_cap * battery_specs['capex_eur_per_kwh'] * battery_specs['opex_percent'] / 100
        electro_opex = electro_power * electro_specs['capex_eur_per_kw'] * electro_specs['opex_percent'] / 100
        
        if 'opex_percent' in fc_specs:
            fc_opex = fc_power * fc_specs['capex_eur_per_kw'] * fc_specs['opex_percent'] / 100
        else:
            fc_opex = fc_power * fc_specs['capex_eur_per_kw'] * 0.03  # 3% default from industry standards
        
        tank_opex = h2_cap * tank_specs['capex_eur_per_kg'] * tank_specs['opex_percent'] / 100
        
        total_opex = battery_opex + electro_opex + fc_opex + tank_opex
        
        # Calculate operational costs (grid import/export from simulation)
        operational_cost = self.solution['total_cost_eur'] - (
            battery_cost + electro_cost + fc_cost + h2_tank_cost + total_opex
        )
        operational_cost = max(operational_cost, 0)
        
        # Prepare data for visualization (convert to INR)
        eur_to_inr = 85.0  # From system_config.json economic parameters
        
        components = ['Battery\n(CAPEX)', 'Electrolyzer\n(CAPEX)', 'Fuel Cell\n(CAPEX)', 
                      'H₂ Tank\n(CAPEX)', 'Annual\nOPEX', 'Grid\nOperations']
        costs = [
            battery_cost * eur_to_inr,
            electro_cost * eur_to_inr,
            fc_cost * eur_to_inr,
            h2_tank_cost * eur_to_inr,
            total_opex * eur_to_inr,
            operational_cost * eur_to_inr
        ]
        colors = ['#8DD3C7', '#BEBADA', '#FB8072', '#FDB462', '#B3DE69', '#FFED6F']
        
        bars = ax.bar(components, costs, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar, cost in zip(bars, costs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'₹{cost:,.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Add technology information as subtitle
        tech_info = f"{battery_type} | {electro_type} Electrolyzer | {fc_type} Fuel Cell"
        scale_info = f"Scale Factor: {scale_factor:.2f} | Installation Factor: {installation_factor:.2f}"
        
        ax.set_ylabel('Cost (INR)', fontsize=12)
        ax.set_title(f'System Cost Breakdown\n{tech_info}\n{scale_info}', 
                    fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'₹{x/1000:.0f}K'))
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Cost breakdown saved: {filepath}")
        print(f"      Technology-specific costs from system_config.json applied")
    
    def create_complete_dashboard(self, filepath: str = 'output/complete_dashboard.png'):
        """Generate comprehensive dashboard with all key metrics."""
        fig = plt.figure(figsize=(16, 10))  # Reduced from 20x12
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        hours = self.hourly_data['hour']
        
        # 1. Power profile (top left, spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(hours, self.hourly_data['solar_kw'], label='Solar', color='#FDB462', linewidth=2)
        ax1.plot(hours, self.hourly_data['wind_kw'], label='Wind', color='#80B1D3', linewidth=2)
        ax1.plot(hours, self.hourly_data['load_kw'], label='Load', color='red', linewidth=2)
        ax1.set_ylabel('Power (kW)')
        ax1.set_title('Power Generation & Load', fontweight='bold')
        ax1.legend(loc='best', fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # 2. Key metrics (top right)
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.axis('off')
        metrics_text = (
            f"SYSTEM CONFIGURATION\n"
            f"{'='*30}\n"
            f"Battery: {self.solution['battery_capacity_kwh']:.0f} kWh\n"
            f"  Type: {self.solution['battery_type']}\n\n"
            f"Electrolyzer: {self.solution['electrolyzer_power_kw']:.0f} kW\n"
            f"  Type: {self.solution['electrolyzer_type']}\n\n"
            f"Fuel Cell: {self.solution['fuel_cell_power_kw']:.0f} kW\n"
            f"  Type: {self.solution['fuel_cell_type']}\n\n"
            f"H₂ Tank: {self.solution['h2_tank_capacity_kg']:.0f} kg\n\n"
            f"{'='*30}\n"
            f"Total Cost: ₹{self.solution['total_cost_eur']*85:,.0f}\n"
            f"CO₂: {self.solution['co2_emissions_kg']:.1f} kg\n"
            f"Grid: {self.solution['grid_import_kwh']:.1f} kWh"
        )
        ax2.text(0.1, 0.5, metrics_text, transform=ax2.transAxes,
                fontsize=10, verticalalignment='center', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        # 3. Battery SOC (middle left)
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(hours, self.hourly_data['battery_soc_pct'], color='blue', linewidth=2)
        ax3.fill_between(hours, 0, self.hourly_data['battery_soc_pct'], alpha=0.3)
        ax3.set_ylabel('SOC (%)')
        ax3.set_title('Battery State of Charge', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 100)
        
        # 4. H2 level (middle center)
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.plot(hours, self.hourly_data['h2_level_pct'], color='purple', linewidth=2)
        ax4.fill_between(hours, 0, self.hourly_data['h2_level_pct'], alpha=0.3, color='purple')
        ax4.set_ylabel('Level (%)')
        ax4.set_title('H₂ Tank Level', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim(0, 100)
        
        # 5. Grid interaction (middle right)
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.bar(hours, self.hourly_data['grid_import_kw'], color='red', alpha=0.7, label='Import')
        ax5.bar(hours, -self.hourly_data['grid_export_kw'], color='green', alpha=0.7, label='Export')
        ax5.set_ylabel('Power (kW)')
        ax5.set_title('Grid Interaction', fontweight='bold')
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)
        ax5.axhline(y=0, color='black', linewidth=0.8)
        
        # 6. Energy balance pie (bottom left)
        ax6 = fig.add_subplot(gs[2, 0])
        solar_energy = self.hourly_data['solar_kw'].sum()
        wind_energy = self.hourly_data['wind_kw'].sum()
        ax6.pie([solar_energy, wind_energy], labels=['Solar', 'Wind'], autopct='%1.0f%%',
               colors=['#FDB462', '#80B1D3'])
        ax6.set_title('Generation Mix', fontweight='bold')
        
        # 7. Component utilization (bottom center)
        ax7 = fig.add_subplot(gs[2, 1])
        battery_util = self.hourly_data['battery_soc_pct'].mean()
        h2_util = self.hourly_data['h2_level_pct'].mean()
        ax7.bar(['Battery', 'H₂ Tank'], [battery_util, h2_util], 
               color=['#8DD3C7', '#BEBADA'], alpha=0.7)
        ax7.set_ylabel('Avg Level (%)')
        ax7.set_title('Storage Utilization', fontweight='bold')
        ax7.set_ylim(0, 100)
        ax7.grid(True, alpha=0.3, axis='y')
        
        # 8. Performance metrics (bottom right)
        ax8 = fig.add_subplot(gs[2, 2])
        ax8.axis('off')
        total_gen = self.hourly_data['total_generation_kw'].sum()
        total_load = self.hourly_data['load_kw'].sum()
        grid_import = self.hourly_data['grid_import_kw'].sum()
        self_sufficiency = (1 - grid_import/total_load) * 100
        
        perf_text = (
            f"PERFORMANCE METRICS\n"
            f"{'='*25}\n\n"
            f"Generation: {total_gen:.1f} kWh\n"
            f"  Solar: {solar_energy:.1f} kWh\n"
            f"  Wind: {wind_energy:.1f} kWh\n\n"
            f"Load: {total_load:.1f} kWh\n\n"
            f"Grid Import: {grid_import:.1f} kWh\n"
            f"Grid Export: {self.hourly_data['grid_export_kw'].sum():.1f} kWh\n\n"
            f"Self-Sufficiency:\n"
            f"  {self_sufficiency:.1f}%"
        )
        ax8.text(0.1, 0.5, perf_text, transform=ax8.transAxes,
                fontsize=10, verticalalignment='center', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
        
        fig.suptitle('Hydrogen-Based Microgrid Operation Dashboard - 24 Hours', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.savefig(filepath, dpi=150, bbox_inches='tight')  # Reduced DPI from 300 to 150
        plt.close()
        
        print(f"   ✅ Complete dashboard saved: {filepath}")
    
    def generate_text_report(self, filepath: str = 'output/operation_report.txt'):
        """Generate detailed text report."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("HYDROGEN-BASED MICROGRID OPERATION REPORT\n")
            f.write("="*80 + "\n\n")
            
            f.write("1. SYSTEM CONFIGURATION\n")
            f.write("-"*80 + "\n")
            f.write(f"Location: {self.user_config.get('location', 'N/A')}\n")
            f.write(f"Simulation Period: 24 hours\n\n")
            
            f.write("Energy Storage:\n")
            f.write(f"  Battery Capacity: {self.solution['battery_capacity_kwh']:.0f} kWh\n")
            f.write(f"  Battery Type: {self.solution['battery_type']}\n")
            f.write(f"  H₂ Tank Capacity: {self.solution['h2_tank_capacity_kg']:.0f} kg\n\n")
            
            f.write("Power Conversion:\n")
            f.write(f"  Electrolyzer: {self.solution['electrolyzer_power_kw']:.0f} kW ({self.solution['electrolyzer_type']})\n")
            f.write(f"  Fuel Cell: {self.solution['fuel_cell_power_kw']:.0f} kW ({self.solution['fuel_cell_type']})\n\n")
            
            f.write("Economics:\n")
            f.write(f"  Total System Cost: ₹{self.solution['total_cost_eur'] * 85:,.0f} INR\n")
            f.write(f"  CO₂ Emissions: {self.solution['co2_emissions_kg']:.2f} kg\n")
            f.write(f"  TOPSIS Score: {self.solution.get('topsis_score', 0):.4f}\n\n")
            
            f.write("="*80 + "\n")
            f.write("2. ENERGY PERFORMANCE\n")
            f.write("-"*80 + "\n")
            
            total_gen = self.hourly_data['total_generation_kw'].sum()
            solar_gen = self.hourly_data['solar_kw'].sum()
            wind_gen = self.hourly_data['wind_kw'].sum()
            total_load = self.hourly_data['load_kw'].sum()
            grid_import = self.hourly_data['grid_import_kw'].sum()
            grid_export = self.hourly_data['grid_export_kw'].sum()
            
            f.write(f"Generation:\n")
            f.write(f"  Solar: {solar_gen:.2f} kWh ({solar_gen/total_gen*100:.1f}%)\n")
            f.write(f"  Wind: {wind_gen:.2f} kWh ({wind_gen/total_gen*100:.1f}%)\n")
            f.write(f"  Total: {total_gen:.2f} kWh\n\n")
            
            f.write(f"Consumption:\n")
            f.write(f"  Load Demand: {total_load:.2f} kWh\n")
            f.write(f"  Grid Import: {grid_import:.2f} kWh\n")
            f.write(f"  Grid Export: {grid_export:.2f} kWh\n")
            f.write(f"  Net Grid: {grid_import - grid_export:.2f} kWh\n\n")
            
            self_sufficiency = (1 - grid_import/total_load) * 100
            f.write(f"Performance:\n")
            f.write(f"  Self-Sufficiency: {self_sufficiency:.1f}%\n")
            f.write(f"  Renewable Fraction: {total_gen/(total_gen + grid_import)*100:.1f}%\n\n")
            
            f.write("="*80 + "\n")
            f.write("3. STORAGE PERFORMANCE\n")
            f.write("-"*80 + "\n")
            
            f.write(f"Battery:\n")
            f.write(f"  Average SOC: {self.hourly_data['battery_soc_pct'].mean():.1f}%\n")
            f.write(f"  Min SOC: {self.hourly_data['battery_soc_pct'].min():.1f}%\n")
            f.write(f"  Max SOC: {self.hourly_data['battery_soc_pct'].max():.1f}%\n")
            f.write(f"  Total Charged: {self.hourly_data[self.hourly_data['battery_power_kw'] > 0]['battery_power_kw'].sum():.2f} kWh\n")
            f.write(f"  Total Discharged: {abs(self.hourly_data[self.hourly_data['battery_power_kw'] < 0]['battery_power_kw'].sum()):.2f} kWh\n\n")
            
            f.write(f"Hydrogen System:\n")
            f.write(f"  Average H₂ Level: {self.hourly_data['h2_level_pct'].mean():.1f}%\n")
            f.write(f"  Min H₂ Level: {self.hourly_data['h2_level_pct'].min():.1f}%\n")
            f.write(f"  Max H₂ Level: {self.hourly_data['h2_level_pct'].max():.1f}%\n")
            f.write(f"  Electrolyzer Energy: {self.hourly_data['electrolyzer_power_kw'].sum():.2f} kWh\n")
            f.write(f"  Fuel Cell Energy: {self.hourly_data['fuel_cell_power_kw'].sum():.2f} kWh\n\n")
            
            f.write("="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        print(f"   ✅ Text report saved: {filepath}")
    
    def generate_summary_report(self, filepath: str = 'output/executive_summary.json'):
        """Generate JSON summary for programmatic access."""
        summary = {
            'system_configuration': {
                'battery_capacity_kwh': self.solution['battery_capacity_kwh'],
                'battery_type': self.solution['battery_type'],
                'electrolyzer_power_kw': self.solution['electrolyzer_power_kw'],
                'electrolyzer_type': self.solution['electrolyzer_type'],
                'fuel_cell_power_kw': self.solution['fuel_cell_power_kw'],
                'fuel_cell_type': self.solution['fuel_cell_type'],
                'h2_tank_capacity_kg': self.solution['h2_tank_capacity_kg']
            },
            'economics': {
                'total_cost_eur': float(self.solution['total_cost_eur']),
                'total_cost_inr': float(self.solution['total_cost_eur'] * 85),
                'co2_emissions_kg': float(self.solution['co2_emissions_kg']),
                'topsis_score': float(self.solution.get('topsis_score', 0))
            },
            'energy_performance': {
                'solar_generation_kwh': float(self.hourly_data['solar_kw'].sum()),
                'wind_generation_kwh': float(self.hourly_data['wind_kw'].sum()),
                'total_generation_kwh': float(self.hourly_data['total_generation_kw'].sum()),
                'load_demand_kwh': float(self.hourly_data['load_kw'].sum()),
                'grid_import_kwh': float(self.hourly_data['grid_import_kw'].sum()),
                'grid_export_kwh': float(self.hourly_data['grid_export_kw'].sum()),
                'self_sufficiency_pct': float((1 - self.hourly_data['grid_import_kw'].sum() / 
                                              self.hourly_data['load_kw'].sum()) * 100)
            },
            'storage_performance': {
                'battery_avg_soc_pct': float(self.hourly_data['battery_soc_pct'].mean()),
                'h2_avg_level_pct': float(self.hourly_data['h2_level_pct'].mean()),
                'battery_cycles': float(abs(self.hourly_data[self.hourly_data['battery_power_kw'] < 0]['battery_power_kw'].sum()) / 
                                       self.solution['battery_capacity_kwh']),
                'electrolyzer_utilization_pct': float(self.hourly_data['electrolyzer_power_kw'].sum() / 
                                                      (self.solution['electrolyzer_power_kw'] * 24) * 100),
                'fuel_cell_utilization_pct': float(self.hourly_data['fuel_cell_power_kw'].sum() / 
                                                   (self.solution['fuel_cell_power_kw'] * 24) * 100)
            }
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        
        print(f"   ✅ Summary report saved: {filepath}")
    
    def generate_all_visualizations(self):
        """Generate all visualizations and reports."""
        print(f"🎨 Generating all visualizations and reports...")
        
        # Create output directory
        Path('output').mkdir(parents=True, exist_ok=True)
        
        # Generate all plots
        self.create_power_profile_plot()
        self.create_battery_operation_plot()
        self.create_hydrogen_system_plot()
        self.create_grid_interaction_plot()
        self.create_energy_balance_plot()
        self.create_utilization_plot()
        self.create_cost_breakdown_plot()
        self.create_complete_dashboard()
        
        # Generate reports
        self.generate_text_report()
        self.generate_summary_report()
        
        print(f"\n✅ All visualizations complete! Generated {self._count_plots() + 2} files.")


if __name__ == "__main__":
    # Test results visualizer
    print("="*60)
    print("TESTING RESULTS VISUALIZER")
    print("="*60)
    
    # Create dummy data
    solution = {
        'battery_capacity_kwh': 200,
        'electrolyzer_power_kw': 20,
        'fuel_cell_power_kw': 15,
        'h2_tank_capacity_kg': 50,
        'electrolyzer_type': 'PEMEC',
        'fuel_cell_type': 'PEMFC',
        'battery_type': 'LI_BATTERY',
        'total_cost_eur': 100000,
        'co2_emissions_kg': 500,
        'grid_import_kwh': 100,
        'topsis_score': 0.85
    }
    
    # Generate dummy hourly data
    hours = np.arange(24)
    solar = np.maximum(0, 50 * np.sin(np.pi * (hours - 6) / 12))
    wind = np.random.rand(24) * 10
    
    hourly_data = pd.DataFrame({
        'hour': hours,
        'solar_kw': solar,
        'wind_kw': wind,
        'total_generation_kw': solar + wind,
        'load_kw': [30] * 24,
        'battery_soc_pct': 50 + 20 * np.sin(hours / 24 * 2 * np.pi),
        'battery_power_kw': np.random.randn(24) * 10,
        'h2_level_pct': 50 + 10 * np.sin(hours / 24 * 2 * np.pi),
        'electrolyzer_power_kw': np.maximum(0, (solar + wind - 30) * 0.5),
        'fuel_cell_power_kw': np.maximum(0, (30 - solar - wind) * 0.3),
        'grid_import_kw': np.maximum(0, 30 - solar - wind),
        'grid_export_kw': np.maximum(0, solar + wind - 30)
    })
    
    power_forecast = {
        'solar_power_kw': solar,
        'wind_power_kw': wind,
        'total_power_kw': solar + wind
    }
    
    user_config = {
        'location': 'Test Location'
    }
    
    # Create visualizer and generate all outputs
    visualizer = ResultsVisualizer(solution, hourly_data, power_forecast, user_config)
    visualizer.generate_all_visualizations()
    
    print(f"\n✅ Test complete! Check the 'output' directory for generated files.")
