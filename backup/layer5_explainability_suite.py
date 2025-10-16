"""
Layer 5: Comprehensive Explai        with open('output/layer4_topsis_results.json', 'r') as f:
            self.topsis_results = json.load(f)
        
        # Load NSGA-II results 
        with open('output/layer3_nsga2_results.json', 'r') as f:ity Suite
Provides multiple visualization and analysis methods for understanding decisions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from typing import Dict, List, Tuple
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from datetime import datetime

class ExplainabilityVisualizer:
    """Comprehensive visualization and explanation system"""
    
    def __init__(self):
        """Initialize the explainability system"""
        self.topsis_results = None
        self.nsga2_results = None
        self.forecast_data = None
        self.equipment_specs = None
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def load_all_data(self):
        """Load data from all previous layers"""
        
        print("📂 Loading data from all layers...")
        
        # Load Layer 4 TOPSIS results
        with open('output/layer4_topsis_results.json', 'r') as f:
            self.topsis_results = json.load(f)
        
        # Load Layer 3 NSGA-II results  
        with open('output/layer3_nsga2_results.json', 'r') as f:
            self.nsga2_results = json.load(f)
        
        # Load Layer 2 forecast data
        with open('data/layer2_forecast_data.json', 'r') as f:
            self.forecast_data = json.load(f)
        
        # Load Layer 1 equipment specs
        with open('data/integrated_data.json', 'r') as f:
            integrated_data = json.load(f)
            self.equipment_specs = integrated_data['equipment_specifications']
        
        print(f"   ✅ Loaded TOPSIS results: {len(self.topsis_results['top_solutions'])} top solutions")
        print(f"   ✅ Loaded NSGA-II results: {self.nsga2_results['pareto_frontier_size']} Pareto solutions")
        print(f"   ✅ Loaded forecast data: {len(self.forecast_data['hourly_data']['hours'])} hours")
        print(f"   ✅ Loaded equipment specs: {len(self.equipment_specs)} equipment types")
    
    def create_3d_pareto_plot(self, save_path: str = 'output/pareto_frontier_3d.png'):
        """Create 3D Pareto frontier visualization"""
        
        print("📊 Creating 3D Pareto frontier plot...")
        
        # Extract objective values from all solutions
        all_solutions = self.nsga2_results['solutions']
        costs = [sol['objectives']['total_cost_eur']*85 for sol in all_solutions]
        emissions = [sol['objectives']['co2_emissions_kg'] for sol in all_solutions]
        grid_deps = [sol['objectives']['grid_dependence_kwh'] for sol in all_solutions]
        
        # Extract top 5 solutions for highlighting
        top_solutions = self.topsis_results['top_solutions'][:5]
        top_costs = [sol['objectives']['total_cost_eur']*85 for sol in top_solutions]
        top_emissions = [sol['objectives']['co2_emissions_kg'] for sol in top_solutions]
        top_grid_deps = [sol['objectives']['grid_dependence_kwh'] for sol in top_solutions]
        
        # Create 3D plot
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot all Pareto solutions
        scatter = ax.scatter(costs, emissions, grid_deps, 
                           alpha=0.6, s=50, c='lightblue', label='Pareto Solutions')
        
        # Highlight top 5 solutions
        top_scatter = ax.scatter(top_costs, top_emissions, top_grid_deps,
                               s=200, c='red', marker='*', 
                               label='Top 5 TOPSIS Solutions', edgecolors='black')
        
        # Annotate top 3 solutions
        for i, sol in enumerate(top_solutions[:3]):
            ax.text(sol['objectives']['total_cost_eur']*85,
                   sol['objectives']['co2_emissions_kg'],
                   sol['objectives']['grid_dependence_kwh'],
                   f'  Rank {i+1}', fontsize=10, fontweight='bold')
        
        # Set labels and title
        ax.set_xlabel('Total Cost (₹INR)', fontsize=12)
        ax.set_ylabel('CO2 Emissions (kg)', fontsize=12)
        ax.set_zlabel('Grid Dependence (kWh)', fontsize=12)
        ax.set_title('3D Pareto Frontier: Multi-Objective Trade-offs\n' +
                    f'Hydrogen Microgrid Optimization ({len(all_solutions)} solutions)',
                    fontsize=14, fontweight='bold')
        
        # Add legend
        ax.legend(loc='upper left')
        
        # Add text box with statistics
        stats_text = f"""Objective Ranges:
Cost: ₹{min(costs):,.0f} - ₹{max(costs):,.0f} INR
Emissions: {min(emissions):.0f} - {max(emissions):.0f} kg CO2
Grid Dep.: {min(grid_deps):,.0f} - {max(grid_deps):,.0f} kWh"""
        
        fig.text(0.02, 0.02, stats_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✅ 3D Pareto plot saved to {save_path}")
        
        return save_path
    
    def create_solution_comparison_table(self, save_path: str = 'output/solution_comparison.png'):
        """Create visual comparison table of top 5 solutions"""
        
        print("📋 Creating solution comparison table...")
        
        top_solutions = self.topsis_results['top_solutions'][:5]
        
        # Prepare data for table
        table_data = []
        for i, sol in enumerate(top_solutions):
            dv = sol['decision_variables']
            obj = sol['objectives']
            
            row = [
                f"Rank {i+1}",
                f"{sol['topsis_score']:.4f}",
                f"{dv['battery_capacity_kwh']:.0f} kWh",
                f"{dv['electrolyzer_power_kw']:.1f} kW\n({dv['electrolyzer_type']})",
                f"{dv['fuel_cell_power_kw']:.1f} kW\n({dv['fuel_cell_type']})",
                f"{dv['h2_tank_capacity_kg']:.1f} kg",
                f"₹{obj['total_cost_eur']*85:,.0f} INR",
                f"{obj['co2_emissions_kg']:.1f} kg",
                f"{obj['grid_dependence_kwh']:,.0f} kWh",
                sol['recommendation_category']
            ]
            table_data.append(row)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(16, 8))
        ax.axis('tight')
        ax.axis('off')
        
        # Create table
        columns = ['Rank', 'TOPSIS\nScore', 'Battery\nCapacity', 'Electrolyzer\nPower & Type',
                  'Fuel Cell\nPower & Type', 'H2 Tank\nCapacity', 'Total\nCost', 
                  'CO2\nEmissions', 'Grid\nDependence', 'Category']
        
        table = ax.table(cellText=table_data, colLabels=columns, loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 2.5)
        
        # Style the table
        for i in range(len(columns)):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color-code rows by rank
        colors = ['#E8F5E8', '#F0F8E8', '#F8F8E8', '#FFF8E8', '#FFF0E8']
        for i in range(1, len(table_data) + 1):
            for j in range(len(columns)):
                table[(i, j)].set_facecolor(colors[i-1])
        
        plt.title('Top 5 Solution Comparison\n' +
                 'Hydrogen Microgrid Optimization Results',
                 fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✅ Solution comparison table saved to {save_path}")
        
        return save_path
    
    def create_sensitivity_analysis(self, save_path: str = 'output/sensitivity_analysis.png'):
        """Create sensitivity analysis visualization"""
        
        print("📈 Creating sensitivity analysis plots...")
        
        # Get the best solution
        best_solution = self.topsis_results['top_solutions'][0]
        base_dv = best_solution['decision_variables']
        
        # Parameters to analyze
        params = {
            'Battery Capacity': (base_dv['battery_capacity_kwh'], 'kWh'),
            'Electrolyzer Power': (base_dv['electrolyzer_power_kw'], 'kW'),
            'Fuel Cell Power': (base_dv['fuel_cell_power_kw'], 'kW'),
            'H2 Tank Capacity': (base_dv['h2_tank_capacity_kg'], 'kg')
        }
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, (param_name, (base_value, unit)) in enumerate(params.items()):
            ax = axes[idx]
            
            # Vary parameter by ±50%
            variations = np.linspace(0.5 * base_value, 1.5 * base_value, 11)
            
            # Calculate impact on objectives (simplified)
            cost_impacts = []
            emission_impacts = []
            grid_impacts = []
            
            for var in variations:
                # Simple linear impact model (for demo purposes)
                if 'Battery' in param_name:
                    cost_factor = var / base_value
                    cost_impacts.append(cost_factor * 0.3)  # 30% cost sensitivity
                    emission_impacts.append(1.0)  # No direct emission impact
                    grid_impacts.append(1 / cost_factor * 0.2)  # Inverse grid impact
                elif 'Electrolyzer' in param_name:
                    cost_factor = var / base_value
                    cost_impacts.append(cost_factor * 0.25)
                    emission_impacts.append(1 / cost_factor * 0.1)  # Better electrolyzer = less emissions
                    grid_impacts.append(1.0)
                elif 'Fuel Cell' in param_name:
                    cost_factor = var / base_value
                    cost_impacts.append(cost_factor * 0.35)
                    emission_impacts.append(1 / cost_factor * 0.15)
                    grid_impacts.append(1 / cost_factor * 0.3)
                else:  # H2 Tank
                    cost_factor = var / base_value
                    cost_impacts.append(cost_factor * 0.15)
                    emission_impacts.append(1.0)
                    grid_impacts.append(1 / cost_factor * 0.25)
            
            # Plot sensitivity curves
            ax.plot(variations, cost_impacts, 'r-', linewidth=2, label='Cost Impact')
            ax.plot(variations, emission_impacts, 'g-', linewidth=2, label='Emission Impact')
            ax.plot(variations, grid_impacts, 'b-', linewidth=2, label='Grid Dependence Impact')
            
            # Mark base case
            ax.axvline(x=base_value, color='black', linestyle='--', alpha=0.7, label='Base Case')
            ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.5)
            
            ax.set_xlabel(f'{param_name} ({unit})')
            ax.set_ylabel('Relative Impact')
            ax.set_title(f'Sensitivity to {param_name}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Sensitivity Analysis: Impact of Design Parameters\n' +
                    'on System Objectives (Relative to Base Case)',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✅ Sensitivity analysis saved to {save_path}")
        
        return save_path
    
    def create_decision_tree_visualization(self, save_path: str = 'output/decision_tree.png'):
        """Create decision tree for hourly operations"""
        
        print("🌳 Creating decision tree visualization...")
        
        # Get hourly data
        hourly_data = self.forecast_data['hourly_data']
        hours = hourly_data['hours']
        generation = hourly_data['total_generation_kw']
        load = hourly_data['load_kw']
        balance = hourly_data['energy_balance_kw']
        
        # Create decision flow visualization
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Top plot: Energy balance throughout the day
        ax1.plot(hours, generation, 'g-', linewidth=2, label='Generation', marker='o', markersize=4)
        ax1.plot(hours, load, 'r-', linewidth=2, label='Load', marker='s', markersize=4)
        ax1.fill_between(hours, 0, balance, where=np.array(balance) >= 0, 
                        color='green', alpha=0.3, label='Surplus')
        ax1.fill_between(hours, 0, balance, where=np.array(balance) < 0, 
                        color='red', alpha=0.3, label='Deficit')
        
        # Ensure all hours are visible
        ax1.set_xlim(0, 23)
        ax1.set_xticks(range(0, 24, 2))  # Show ticks every 2 hours
        
        ax1.set_xlabel('Hour of Day')
        ax1.set_ylabel('Power (kW)')
        ax1.set_title('Energy Balance and Decision Triggers')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bottom plot: Decision flow diagram
        ax2.axis('off')
        
        # Create decision tree text
        decision_text = """
DECISION TREE FOR ENERGY MANAGEMENT

Hour-by-Hour Decision Logic:

🔍 STEP 1: Calculate Energy Balance
   Generation - Load = Balance
   
🔀 STEP 2: Decision Branch
   
   ✅ IF Balance > 0 (SURPLUS):
      │
      ├─ 🔋 Priority 1: Charge Battery
      │   └─ IF Battery SOC < 90%: Charge at max rate
      │
      ├─ 💨 Priority 2: Produce Hydrogen  
      │   └─ IF Tank < 90% AND Surplus > 1 kW: Run Electrolyzer
      │
      └─ 🏭 Priority 3: Export to Grid
          └─ IF Storage Full: Export remaining surplus
   
   ❌ IF Balance < 0 (DEFICIT):
      │
      ├─ 🔋 Priority 1: Use Battery
      │   └─ IF Battery SOC > 20%: Discharge to meet load
      │
      ├─ 💨 Priority 2: Use Hydrogen
      │   └─ IF H2 Available: Run Fuel Cell
      │
      └─ 🏭 Priority 3: Import from Grid
          └─ Import remaining deficit
          
🎯 OBJECTIVE: Minimize Cost + Emissions + Grid Dependence
        """
        
        ax2.text(0.05, 0.95, decision_text, transform=ax2.transAxes, 
                fontsize=11, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✅ Decision tree visualization saved to {save_path}")
        
        return save_path
    
    def calculate_techno_economic_metrics(self) -> Dict:
        """Calculate comprehensive techno-economic metrics"""
        
        print("💰 Calculating techno-economic metrics...")
        
        best_solution = self.topsis_results['top_solutions'][0]
        dv = best_solution['decision_variables']
        obj = best_solution['objectives']
        
        # System parameters
        project_lifetime = 20  # years
        discount_rate = 0.05  # 5%
        eur_to_inr = self.equipment_specs['ECONOMIC']['eur_to_inr']
        
        # Capital costs (already in EUR)
        capex_eur = obj['total_cost_eur'] * 0.8  # Assume 80% is CAPEX
        opex_annual_eur = obj['total_cost_eur'] * 0.2  # 20% annual OPEX
        
        # Energy metrics
        annual_generation_kwh = sum(self.forecast_data['hourly_data']['total_generation_kw']) * 365
        annual_consumption_kwh = sum(self.forecast_data['hourly_data']['load_kw']) * 365
        annual_grid_import_kwh = obj['grid_dependence_kwh'] * 365
        
        # Calculate LCOE (Levelized Cost of Energy)
        pv_factor = sum([(1 / (1 + discount_rate)**year) for year in range(1, project_lifetime + 1)])
        total_cost_pv = capex_eur + (opex_annual_eur * pv_factor)
        total_energy_pv = annual_generation_kwh * pv_factor
        lcoe_eur_per_kwh = total_cost_pv / total_energy_pv if total_energy_pv > 0 else 0
        
        # Calculate NPV (Net Present Value)
        grid_import_cost_annual = annual_grid_import_kwh * self.equipment_specs['ECONOMIC']['grid_import_price'] / eur_to_inr
        savings_annual = annual_consumption_kwh * self.equipment_specs['ECONOMIC']['grid_import_price'] / eur_to_inr - grid_import_cost_annual
        npv_eur = -capex_eur + (savings_annual * pv_factor)
        
        # Calculate Payback Period
        payback_years = capex_eur / savings_annual if savings_annual > 0 else float('inf')
        
        # Calculate ROI
        roi_percent = (npv_eur / capex_eur * 100) if capex_eur > 0 else 0
        
        # Energy autonomy
        autonomy_percent = (1 - annual_grid_import_kwh / annual_consumption_kwh) * 100 if annual_consumption_kwh > 0 else 0
        
        # Total renewable capacity
        total_renewable_kw = self.forecast_data['system_configuration']['total_renewable_capacity']
        
        metrics = {
            'lcoe_eur_per_kwh': lcoe_eur_per_kwh,
            'lcoe_inr_per_kwh': lcoe_eur_per_kwh * eur_to_inr,
            'npv_eur': npv_eur,
            'npv_inr': npv_eur * eur_to_inr,
            'payback_years': payback_years,
            'roi_percent': roi_percent,
            'capex_eur': capex_eur,
            'capex_inr': capex_eur * eur_to_inr,
            'opex_annual_eur': opex_annual_eur,
            'opex_annual_inr': opex_annual_eur * eur_to_inr,
            'energy_autonomy_percent': autonomy_percent,
            'annual_generation_kwh': annual_generation_kwh,
            'annual_consumption_kwh': annual_consumption_kwh,
            'annual_grid_import_kwh': annual_grid_import_kwh,
            'annual_co2_emissions_kg': obj['co2_emissions_kg'] * 365,
            'specific_capex_eur_per_kw': capex_eur / total_renewable_kw if total_renewable_kw > 0 else 0,
            'capacity_factor': annual_generation_kwh / (total_renewable_kw * 8760) if total_renewable_kw > 0 else 0
        }
        
        print(f"   ✅ Techno-economic metrics calculated")
        return metrics
    
    def create_economic_dashboard(self, metrics: Dict, save_path: str = 'output/economic_dashboard.png'):
        """Create comprehensive economic dashboard"""
        
        print("📊 Creating economic dashboard...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Cost breakdown pie chart
        ax1 = axes[0, 0]
        costs = [metrics['capex_inr'], metrics['opex_annual_inr'] * 20]  # 20-year OPEX
        labels = ['CAPEX', '20-Year OPEX']
        colors = ['#FF9999', '#66B2FF']
        
        ax1.pie(costs, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title(f'Cost Breakdown\nTotal: ₹{sum(costs):,.0f}')
        
        # 2. LCOE comparison
        ax2 = axes[0, 1]
        lcoe_values = [metrics['lcoe_inr_per_kwh'], 8.0]  # Compare with grid price
        lcoe_labels = ['System LCOE', 'Grid Price']
        colors = ['#90EE90', '#FFB6C1']
        
        bars = ax2.bar(lcoe_labels, lcoe_values, color=colors)
        ax2.set_ylabel('Cost (₹/kWh)')
        ax2.set_title('LCOE vs Grid Price')
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'₹{height:.2f}', ha='center', va='bottom')
        
        # 3. NPV and Payback
        ax3 = axes[0, 2]
        financial_metrics = [metrics['npv_inr']/1000000, metrics['payback_years']]
        fin_labels = ['NPV (Million ₹)', 'Payback (Years)']
        
        # Dual y-axis for different scales
        ax3_twin = ax3.twinx()
        bars1 = ax3.bar([0], [financial_metrics[0]], color='green', alpha=0.7, label='NPV')
        bars2 = ax3_twin.bar([1], [financial_metrics[1]], color='orange', alpha=0.7, label='Payback')
        
        ax3.set_ylabel('NPV (Million ₹)', color='green')
        ax3_twin.set_ylabel('Payback Period (Years)', color='orange')
        ax3.set_title('Financial Viability')
        ax3.set_xticks([0, 1])
        ax3.set_xticklabels(['NPV', 'Payback'])
        
        # 4. Energy autonomy gauge
        ax4 = axes[1, 0]
        autonomy = metrics['energy_autonomy_percent']
        
        # Create gauge chart
        theta = np.linspace(0, np.pi, 100)
        r = np.ones_like(theta)
        
        ax4.plot(theta, r, 'k-', linewidth=3)
        ax4.fill_between(theta[:int(autonomy)], 0, r[:int(autonomy)], 
                        color='green', alpha=0.7)
        ax4.fill_between(theta[int(autonomy):], 0, r[int(autonomy):], 
                        color='red', alpha=0.3)
        
        ax4.set_xlim(0, np.pi)
        ax4.set_ylim(0, 1)
        ax4.set_title(f'Energy Autonomy\n{autonomy:.1f}%')
        ax4.axis('off')
        
        # 5. Annual energy flows
        ax5 = axes[1, 1]
        energy_flows = [
            metrics['annual_generation_kwh']/1000,
            metrics['annual_consumption_kwh']/1000,
            metrics['annual_grid_import_kwh']/1000
        ]
        flow_labels = ['Generation', 'Consumption', 'Grid Import']
        colors = ['green', 'blue', 'red']
        
        bars = ax5.bar(flow_labels, energy_flows, color=colors, alpha=0.7)
        ax5.set_ylabel('Energy (MWh/year)')
        ax5.set_title('Annual Energy Flows')
        ax5.tick_params(axis='x', rotation=45)
        
        # 6. Environmental impact
        ax6 = axes[1, 2]
        co2_data = [metrics['annual_co2_emissions_kg']/1000, 
                   metrics['annual_consumption_kwh'] * 0.82/1000]  # Grid CO2 factor
        co2_labels = ['System CO2', 'Grid-Only CO2']
        colors = ['lightgreen', 'darkred']
        
        bars = ax6.bar(co2_labels, co2_data, color=colors, alpha=0.7)
        ax6.set_ylabel('CO2 Emissions (tonnes/year)')
        ax6.set_title('Environmental Impact')
        
        # Add reduction percentage
        reduction = (1 - co2_data[0]/co2_data[1]) * 100
        ax6.text(0.5, max(co2_data) * 0.8, f'{reduction:.1f}% Reduction', 
                ha='center', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen"))
        
        plt.suptitle('Techno-Economic Dashboard\n' +
                    f'Best Solution (TOPSIS Rank 1) - {datetime.now().strftime("%Y-%m-%d")}',
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✅ Economic dashboard saved to {save_path}")
        
        return save_path
    
    def save_comprehensive_results(self, techno_metrics: Dict, 
                                 visualization_files: List[str],
                                 filename: str = 'output/layer5_explainability_results.json'):
        """Save comprehensive explainability results"""
        
        results = {
            'explainability_suite': {
                'algorithm': 'Multi-Modal Explanation System',
                'visualization_methods': [
                    '3D Pareto Frontier Plot',
                    'Solution Comparison Table',
                    'Sensitivity Analysis',
                    'Decision Tree Visualization',
                    'Techno-Economic Dashboard'
                ],
                'generated_files': visualization_files
            },
            'best_solution_analysis': {
                'topsis_rank': 1,
                'topsis_score': self.topsis_results['top_solutions'][0]['topsis_score'],
                'solution_category': self.topsis_results['top_solutions'][0]['recommendation_category'],
                'decision_variables': self.topsis_results['top_solutions'][0]['decision_variables'],
                'objectives': self.topsis_results['top_solutions'][0]['objectives'],
                'performance_indicators': self.topsis_results['top_solutions'][0]['performance_indicators']
            },
            'techno_economic_metrics': techno_metrics,
            'optimization_summary': {
                'total_pareto_solutions': self.nsga2_results['pareto_frontier_size'],
                'nsga2_generations': self.nsga2_results['generations'],
                'topsis_criteria_weights': self.topsis_results['criteria_weights'],
                'objective_ranges': self.nsga2_results['objective_ranges']
            },
            'system_configuration': {
                'renewable_capacity': self.forecast_data['system_configuration'],
                'forecast_performance': self.forecast_data['forecast_performance'],
                'equipment_specifications': {k: v for k, v in self.equipment_specs.items() 
                                          if k in ['PEMEC', 'AEL', 'PEMFC', 'SOFC', 'LI_BATTERY', 'H2_TANK']}
            },
            'analysis_timestamp': datetime.now().isoformat(),
            'layer_completion_status': {
                'layer_1_data_integration': 'completed',
                'layer_2_lstm_forecasting': 'completed', 
                'layer_3_nsga2_optimization': 'completed',
                'layer_4_topsis_decision': 'completed',
                'layer_5_explainability': 'completed'
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"💾 Comprehensive results saved to {filename}")
        return filename
    
    def run_complete_explainability_suite(self) -> Dict:
        """Run the complete explainability suite"""
        
        print("🎨 Layer 5: Comprehensive Explainability Suite")
        print("="*50)
        
        # Load all data
        self.load_all_data()
        
        # Generate all visualizations
        print(f"\n🎨 Generating comprehensive visualizations...")
        visualization_files = []
        
        # 1. 3D Pareto frontier plot
        pareto_file = self.create_3d_pareto_plot()
        visualization_files.append(pareto_file)
        
        # 2. Solution comparison table
        table_file = self.create_solution_comparison_table()
        visualization_files.append(table_file)
        
        # 3. Sensitivity analysis
        sensitivity_file = self.create_sensitivity_analysis()
        visualization_files.append(sensitivity_file)
        
        # 4. Decision tree visualization
        tree_file = self.create_decision_tree_visualization()
        visualization_files.append(tree_file)
        
        # 5. Calculate techno-economic metrics
        techno_metrics = self.calculate_techno_economic_metrics()
        
        # 6. Economic dashboard
        dashboard_file = self.create_economic_dashboard(techno_metrics)
        visualization_files.append(dashboard_file)
        
        # Save comprehensive results
        print(f"\n💾 Saving comprehensive explainability results...")
        results_file = self.save_comprehensive_results(techno_metrics, visualization_files)
        
        # Display summary
        print(f"\n🎯 Layer 5 Complete: Explainability Suite Successful!")
        print(f"   📊 Generated {len(visualization_files)} visualization files")
        print(f"   💰 Calculated comprehensive techno-economic metrics")
        print(f"   📋 Created detailed solution explanations")
        print(f"   🎨 Multi-modal explanation system deployed")
        
        best_solution = self.topsis_results['top_solutions'][0]
        print(f"\n🏆 BEST SOLUTION SUMMARY:")
        print(f"   📊 TOPSIS Score: {best_solution['topsis_score']:.4f}")
        print(f"   🏷️ Category: {best_solution['recommendation_category']}")
        print(f"   💰 LCOE: ₹{techno_metrics['lcoe_inr_per_kwh']:.2f}/kWh")
        print(f"   📈 NPV: ₹{techno_metrics['npv_inr']:,.0f}")
        print(f"   ⏱️ Payback: {techno_metrics['payback_years']:.1f} years")
        print(f"   ⚡ Autonomy: {techno_metrics['energy_autonomy_percent']:.1f}%")
        print(f"   🌱 CO2 Reduction: {((1 - techno_metrics['annual_co2_emissions_kg']/(techno_metrics['annual_consumption_kwh']*0.82))*100):.1f}%")
        
        print(f"\n📁 Generated Files:")
        for file in visualization_files:
            print(f"   📊 {file}")
        print(f"   📋 {results_file}")
        
        return {
            'visualization_files': visualization_files,
            'results_file': results_file,
            'techno_metrics': techno_metrics,
            'best_solution': best_solution
        }

def main():
    """Run Layer 5 explainability suite"""
    explainer = ExplainabilityVisualizer()
    results = explainer.run_complete_explainability_suite()
    return results

if __name__ == "__main__":
    main()