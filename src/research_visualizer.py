"""
Research Visualizer
===================
Generates only the essential visualizations for research publication:
1. Pareto Front with TOPSIS Top 5 highlighted
2. Cost Breakdown and Technical Metrics for Best Solution
3. Sensitivity Analysis
"""

import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any, List
import seaborn as sns

# Set style for publication-quality figures
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ResearchVisualizer:
    """
    Creates publication-ready visualizations for research paper.
    """
    
    def __init__(self, pareto_solutions: List[Dict], top_5_solutions: List[Dict], 
                 best_solution: Dict, metrics: Dict[str, Any]):
        """
        Initialize with hardcoded results.
        
        Args:
            pareto_solutions: All 100 Pareto-optimal solutions
            top_5_solutions: Top 5 solutions from TOPSIS
            best_solution: Best solution (Rank 1)
            metrics: Performance metrics
        """
        self.pareto_solutions = pareto_solutions
        self.top_5_solutions = top_5_solutions
        self.best_solution = best_solution
        self.metrics = metrics
        
    def generate_all_figures(self, output_dir: str = 'output'):
        """Generate all 3 research figures."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*80)
        print("GENERATING RESEARCH FIGURES")
        print("="*80)
        
        # Figure 1: Pareto Front with TOPSIS highlights
        self.plot_pareto_front(str(output_path / 'fig1_pareto_front.png'))
        
        # Figure 2: Best Solution Metrics
        self.plot_best_solution_metrics(str(output_path / 'fig2_best_solution_metrics.png'))
        
        # Figure 3: Sensitivity Analysis
        self.plot_sensitivity_analysis(str(output_path / 'fig3_sensitivity_analysis.png'))
        
        print("\n✅ All research figures generated!")
        print(f"   Output directory: {output_dir}/")
        
    def plot_pareto_front(self, filepath: str):
        """
        Figure 1: 3D Pareto Front with Top 5 TOPSIS solutions highlighted.
        """
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Extract objectives from all Pareto solutions
        costs = [s['total_cost_eur'] * 85 / 1e6 for s in self.pareto_solutions]  # Convert to Million INR
        emissions = [s['co2_emissions_kg'] for s in self.pareto_solutions]
        grid = [s['grid_import_kwh'] for s in self.pareto_solutions]
        
        # Plot all Pareto solutions (gray points)
        ax.scatter(costs, emissions, grid, c='lightgray', s=30, alpha=0.5, 
                  label='Pareto Front (n=100)', edgecolors='gray', linewidth=0.5)
        
        # Extract and plot Top 5 TOPSIS solutions
        top5_costs = [s['total_cost_eur'] * 85 / 1e6 for s in self.top_5_solutions]
        top5_emissions = [s['co2_emissions_kg'] for s in self.top_5_solutions]
        top5_grid = [s['grid_import_kwh'] for s in self.top_5_solutions]
        
        # Color map for top 5 (gradient from best to 5th)
        colors = ['#FF0000', '#FF6600', '#FFAA00', '#FFDD00', '#FFFF00']  # Red to Yellow
        
        for i, (c, e, g, color) in enumerate(zip(top5_costs, top5_emissions, top5_grid, colors)):
            ax.scatter(c, e, g, c=color, s=200, edgecolors='black', linewidth=2,
                      label=f'Rank {i+1} (TOPSIS: {self.top_5_solutions[i]["topsis_score"]:.3f})',
                      marker='*', zorder=10)
        
        # Labels and title
        ax.set_xlabel('Total Cost (Million ₹)', fontsize=12, fontweight='bold')
        ax.set_ylabel('CO₂ Emissions (kg/day)', fontsize=12, fontweight='bold')
        ax.set_zlabel('Grid Import (kWh/day)', fontsize=12, fontweight='bold')
        ax.set_title('Pareto Front with TOPSIS Top 5 Solutions Highlighted\n' + 
                    'Multi-Objective Optimization: Cost vs Emissions vs Grid Dependence',
                    fontsize=14, fontweight='bold', pad=20)
        
        # Legend
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
        
        # Grid
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Figure 1 saved: {filepath}")
        
    def plot_best_solution_metrics(self, filepath: str):
        """
        Figure 2: Cost Breakdown (CAPEX) and Technical Metrics for Best Solution.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Left panel: CAPEX Breakdown
        capex = self.metrics['capex']
        components = ['Battery', 'Electrolyzer', 'Fuel Cell', 'H₂ Tank']
        costs_inr = [capex['battery_inr'], capex['electrolyzer_inr'], 
                     capex['fuel_cell_inr'], capex['h2_tank_inr']]
        colors = ['#8DD3C7', '#BEBADA', '#FB8072', '#FDB462']
        
        bars = ax1.bar(components, costs_inr, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar, cost in zip(bars, costs_inr):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'₹{cost/1e6:.2f}M', ha='center', va='bottom', 
                    fontsize=11, fontweight='bold')
        
        ax1.set_ylabel('CAPEX (₹ Million)', fontsize=12, fontweight='bold')
        ax1.set_title(f'CAPEX Breakdown - Best Solution\n' + 
                     f'{self.best_solution["battery_type"]} | {self.best_solution["electrolyzer_type"]} | {self.best_solution["fuel_cell_type"]}',
                     fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.set_ylim(0, max(costs_inr) * 1.2)
        
        # Right panel: Technical Metrics
        tech = self.metrics['technical']
        config = self.metrics['configuration']
        opex = self.metrics['opex']
        
        metrics_data = [
            f"Battery Capacity: {config['battery_capacity_kwh']:.1f} kWh",
            f"Electrolyzer Power: {config['electrolyzer_power_kw']:.1f} kW",
            f"Fuel Cell Power: {config['fuel_cell_power_kw']:.1f} kW",
            f"H₂ Tank Capacity: {config['h2_tank_capacity_kg']:.1f} kg",
            "",
            f"Self-Sufficiency: {tech['self_sufficiency_pct']:.1f}%",
            f"Renewable Fraction: {tech['renewable_fraction_pct']:.1f}%",
            f"Grid Import: {tech['grid_import_kwh']:.0f} kWh/day",
            f"CO₂ Emissions: {tech['co2_emissions_kg']:.0f} kg/day",
            "",
            f"Total CAPEX: ₹{capex['total_inr']/1e6:.2f}M",
            f"Annual OPEX: ₹{opex['total_inr']/1e3:.0f}K",
            f"TOPSIS Score: {config['topsis_score']:.4f}"
        ]
        
        ax2.axis('off')
        ax2.text(0.05, 0.95, 'Technical Specifications & Performance',
                fontsize=14, fontweight='bold', va='top', transform=ax2.transAxes)
        
        y_pos = 0.88
        for metric in metrics_data:
            if metric == "":
                y_pos -= 0.04
            else:
                if ':' in metric:
                    label, value = metric.split(':', 1)
                    ax2.text(0.05, y_pos, label + ':', fontsize=11, fontweight='bold',
                            va='top', transform=ax2.transAxes)
                    ax2.text(0.55, y_pos, value.strip(), fontsize=11,
                            va='top', transform=ax2.transAxes)
                else:
                    ax2.text(0.05, y_pos, metric, fontsize=11,
                            va='top', transform=ax2.transAxes)
                y_pos -= 0.06
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Figure 2 saved: {filepath}")
        
    def plot_sensitivity_analysis(self, filepath: str):
        """
        Figure 3: Sensitivity Analysis - Impact of key parameters on Total Cost.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        base_cost = self.best_solution['total_cost_eur']
        
        # Parameter 1: Battery Capacity (±50%)
        battery_range = np.linspace(0.5, 1.5, 20)
        battery_costs = []
        for factor in battery_range:
            new_cap = self.best_solution['battery_capacity_kwh'] * factor
            battery_specs = self._get_battery_specs()
            cost_diff = (new_cap - self.best_solution['battery_capacity_kwh']) * battery_specs['capex_eur_per_kwh'] * 1.15
            battery_costs.append((base_cost + cost_diff) * 85 / 1e6)
        
        axes[0, 0].plot(battery_range * 100, battery_costs, 'o-', linewidth=2, markersize=6, color='#8DD3C7')
        axes[0, 0].axvline(100, color='red', linestyle='--', linewidth=1.5, label='Current Design')
        axes[0, 0].set_xlabel('Battery Capacity (% of baseline)', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Total Cost (₹ Million)', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Sensitivity to Battery Capacity', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Parameter 2: Electrolyzer Power (±50%)
        electro_range = np.linspace(0.5, 1.5, 20)
        electro_costs = []
        for factor in electro_range:
            new_power = self.best_solution['electrolyzer_power_kw'] * factor
            electro_specs = self._get_electrolyzer_specs()
            cost_diff = (new_power - self.best_solution['electrolyzer_power_kw']) * electro_specs['capex_eur_per_kw'] * 1.15
            electro_costs.append((base_cost + cost_diff) * 85 / 1e6)
        
        axes[0, 1].plot(electro_range * 100, electro_costs, 's-', linewidth=2, markersize=6, color='#BEBADA')
        axes[0, 1].axvline(100, color='red', linestyle='--', linewidth=1.5, label='Current Design')
        axes[0, 1].set_xlabel('Electrolyzer Power (% of baseline)', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Total Cost (₹ Million)', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Sensitivity to Electrolyzer Power', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # Parameter 3: Fuel Cell Power (±50%)
        fc_range = np.linspace(0.5, 1.5, 20)
        fc_costs = []
        for factor in fc_range:
            new_power = self.best_solution['fuel_cell_power_kw'] * factor
            fc_specs = self._get_fc_specs()
            cost_diff = (new_power - self.best_solution['fuel_cell_power_kw']) * fc_specs['capex_eur_per_kw'] * 1.15
            fc_costs.append((base_cost + cost_diff) * 85 / 1e6)
        
        axes[1, 0].plot(fc_range * 100, fc_costs, '^-', linewidth=2, markersize=6, color='#FB8072')
        axes[1, 0].axvline(100, color='red', linestyle='--', linewidth=1.5, label='Current Design')
        axes[1, 0].set_xlabel('Fuel Cell Power (% of baseline)', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Total Cost (₹ Million)', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('Sensitivity to Fuel Cell Power', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        
        # Parameter 4: H2 Tank Capacity (±50%)
        tank_range = np.linspace(0.5, 1.5, 20)
        tank_costs = []
        for factor in tank_range:
            new_cap = self.best_solution['h2_tank_capacity_kg'] * factor
            tank_specs = self._get_tank_specs()
            cost_diff = (new_cap - self.best_solution['h2_tank_capacity_kg']) * tank_specs['capex_eur_per_kg'] * 1.15
            tank_costs.append((base_cost + cost_diff) * 85 / 1e6)
        
        axes[1, 1].plot(tank_range * 100, tank_costs, 'd-', linewidth=2, markersize=6, color='#FDB462')
        axes[1, 1].axvline(100, color='red', linestyle='--', linewidth=1.5, label='Current Design')
        axes[1, 1].set_xlabel('H₂ Tank Capacity (% of baseline)', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('Total Cost (₹ Million)', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Sensitivity to H₂ Tank Capacity', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        plt.suptitle('Sensitivity Analysis: Impact of Design Parameters on Total System Cost',
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Figure 3 saved: {filepath}")
    
    def _get_battery_specs(self):
        """Load battery specs from config."""
        with open('data/system_config.json', 'r') as f:
            config = json.load(f)
        return config['battery_options'][self.best_solution['battery_type']]
    
    def _get_electrolyzer_specs(self):
        """Load electrolyzer specs from config."""
        with open('data/system_config.json', 'r') as f:
            config = json.load(f)
        return config['electrolyzer_options'][self.best_solution['electrolyzer_type']]
    
    def _get_fc_specs(self):
        """Load fuel cell specs from config."""
        with open('data/system_config.json', 'r') as f:
            config = json.load(f)
        return config['fuel_cell_options'][self.best_solution['fuel_cell_type']]
    
    def _get_tank_specs(self):
        """Load H2 tank specs from config."""
        with open('data/system_config.json', 'r') as f:
            config = json.load(f)
        return config['h2_storage']
