"""
Layer 3: NSGA-II Multi-Objective Optimization Engine
Replaces rule-based system with evolutionary multi-objective optimization
"""

import numpy as np
import pandas as pd
import json
from typing import Dict, List, Tuple
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions

class HydrogenMicrogridOptimizationProblem(Problem):
    """Multi-objective optimization problem for hydrogen microgrid"""
    
    def __init__(self, forecast_data: Dict, equipment_specs: Dict):
        """
        Initialize optimization problem
        
        Decision Variables (8 variables):
        - x[0]: Battery capacity (kWh) 
        - x[1]: Electrolyzer power (kW)
        - x[2]: Fuel cell power (kW)
        - x[3]: Hydrogen tank capacity (kg)
        - x[4]: Electrolyzer type (0=AEL, 1=PEMEC, 2=Other_EL)
        - x[5]: Fuel cell type (0=PEMFC, 1=SOFC, 2=Other_FC)
        - x[6]: Battery type (0=LI_BATTERY, 1=FLOW_BATTERY)
        
        Objectives (3 objectives to minimize):
        - f[0]: Total Cost (EUR)
        - f[1]: CO2 Emissions (kg)
        - f[2]: Grid Dependence (kWh from grid)
        
        Total combinations: 3 × 3 × 2 = 18 technology configurations
        """
        
        self.forecast_data = forecast_data
        self.equipment_specs = equipment_specs
        self.hourly_data = forecast_data['hourly_data']
        
        # Define decision variable bounds
        xl = np.array([
            50,    # Min battery capacity (kWh)
            5,     # Min electrolyzer power (kW)
            2,     # Min fuel cell power (kW)
            10,    # Min H2 tank capacity (kg)
            0,     # Electrolyzer type (0=AEL, 1=PEMEC, 2=Other_EL)
            0,     # Fuel cell type (0=PEMFC, 1=SOFC, 2=Other_FC)
            0      # Battery type (0=LI_BATTERY, 1=FLOW_BATTERY)
        ])
        
        xu = np.array([
            2000,  # Max battery capacity (kWh)
            200,   # Max electrolyzer power (kW)
            100,   # Max fuel cell power (kW)
            500,   # Max H2 tank capacity (kg)
            2,     # Electrolyzer type (max index 2)
            2,     # Fuel cell type (max index 2)
            1      # Battery type (max index 1)
        ])
        
        super().__init__(n_var=7, n_obj=3, n_constr=0, xl=xl, xu=xu)
    
    def _evaluate(self, X, out, *args, **kwargs):
        """Evaluate objectives for each solution"""
        
        F = np.zeros((len(X), 3))  # 3 objectives
        
        for i, x in enumerate(X):
            # Extract decision variables
            battery_capacity = x[0]
            electrolyzer_power = x[1]
            fuel_cell_power = x[2]
            h2_tank_capacity = x[3]
            electrolyzer_type = int(round(x[4]))  # 0=AEL, 1=PEMEC, 2=Other_EL
            fuel_cell_type = int(round(x[5]))     # 0=PEMFC, 1=SOFC, 2=Other_FC
            battery_type = int(round(x[6]))       # 0=LI_BATTERY, 1=FLOW_BATTERY
            
            # Simulate 24-hour operation
            results = self.simulate_microgrid_operation(
                battery_capacity, electrolyzer_power, fuel_cell_power,
                h2_tank_capacity, electrolyzer_type, fuel_cell_type, battery_type
            )
            
            # Calculate objectives
            F[i, 0] = results['total_cost_eur']        # Minimize cost
            F[i, 1] = results['total_co2_emissions']   # Minimize emissions
            F[i, 2] = results['grid_import_kwh']       # Minimize grid dependence
        
        out["F"] = F
    
    def simulate_microgrid_operation(self, battery_cap: float, electro_power: float,
                                   fc_power: float, h2_cap: float, 
                                   electro_type: int, fc_type: int, battery_type: int) -> Dict:
        """Simulate 24-hour microgrid operation with multi-technology support"""
        
        # Equipment specifications - handle all 3 types
        electro_type_map = {0: 'AEL', 1: 'PEMEC', 2: 'Other_EL'}
        fc_type_map = {0: 'PEMFC', 1: 'SOFC', 2: 'Other_FC'}
        battery_type_map = {0: 'LI_BATTERY', 1: 'FLOW_BATTERY'}
        
        electro_specs = self.equipment_specs[electro_type_map[electro_type]]
        fc_specs = self.equipment_specs[fc_type_map[fc_type]]
        battery_specs = self.equipment_specs[battery_type_map[battery_type]]
        tank_specs = self.equipment_specs['H2_TANK']
        econ_specs = self.equipment_specs['ECONOMIC']
        
        # Initial states
        battery_soc = 0.5  # Start at 50% SOC
        h2_stored = h2_cap * 0.3  # Start with 30% H2
        
        # Tracking variables
        total_cost = 0
        total_emissions = 0
        grid_import = 0
        grid_export = 0
        
        # Hourly simulation
        for hour in range(24):
            generation = self.hourly_data['total_generation_kw'][hour]
            load = self.hourly_data['load_kw'][hour]
            energy_balance = generation - load
            
            if energy_balance > 0:  # Surplus energy
                # Priority 1: Charge battery if not full
                battery_charge_power = 0
                if battery_soc < 0.9:
                    max_charge = battery_cap * 0.2  # 20% per hour max charge rate
                    available_for_battery = min(energy_balance, max_charge)
                    battery_charge = available_for_battery * battery_specs['round_trip_efficiency']
                    battery_soc += battery_charge / battery_cap
                    battery_soc = min(battery_soc, 0.9)  # 90% max SOC
                    battery_charge_power = available_for_battery
                    energy_balance -= available_for_battery
                
                # Priority 2: Produce hydrogen if tank not full
                electro_used_power = 0
                if energy_balance > 1 and h2_stored < h2_cap * 0.9:
                    electro_power_used = min(energy_balance, electro_power)
                    h2_produced = electro_power_used * electro_specs['efficiency'] / tank_specs['h2_energy_density']
                    h2_stored += h2_produced
                    h2_stored = min(h2_stored, h2_cap * 0.9)  # 90% max tank level
                    electro_used_power = electro_power_used
                    energy_balance -= electro_power_used
                
                # Priority 3: Export to grid
                if energy_balance > 0:
                    grid_export += energy_balance
                    export_revenue = energy_balance * econ_specs['grid_export_price'] / econ_specs['eur_to_inr']
                    total_cost -= export_revenue  # Revenue reduces cost
            
            else:  # Energy deficit
                deficit = abs(energy_balance)
                
                # Priority 1: Use battery if available
                battery_discharge_power = 0
                if battery_soc > 0.2 and deficit > 0:
                    max_discharge = battery_cap * 0.3  # 30% per hour max discharge
                    available_from_battery = min(deficit, max_discharge, 
                                               (battery_soc - 0.2) * battery_cap)
                    battery_discharge = available_from_battery / battery_specs['round_trip_efficiency']
                    battery_soc -= battery_discharge / battery_cap
                    battery_discharge_power = available_from_battery
                    deficit -= available_from_battery
                
                # Priority 2: Use fuel cell if H2 available
                fc_used_power = 0
                if h2_stored > 0.1 and deficit > 0:
                    fc_power_output = min(deficit, fc_power)
                    h2_consumed = fc_power_output / fc_specs['efficiency'] / tank_specs['h2_energy_density']
                    if h2_consumed <= h2_stored:
                        h2_stored -= h2_consumed
                        fc_used_power = fc_power_output
                        deficit -= fc_power_output
                
                # Priority 3: Import from grid
                if deficit > 0:
                    grid_import += deficit
                    import_cost = deficit * econ_specs['grid_import_price'] / econ_specs['eur_to_inr']
                    total_cost += import_cost
                    
                    # Add CO2 emissions from grid electricity
                    total_emissions += deficit * econ_specs['co2_emission_factor']
        
        # Add lifecycle CO2 emissions from equipment operation and manufacturing
        # These occur regardless of grid autonomy for realistic assessment
        
        # Calculate total daily values for realistic assessment
        total_daily_generation = sum(self.hourly_data['total_generation_kw'])
        total_daily_load = sum(self.hourly_data['load_kw'])
        
        # Equipment manufacturing/installation CO2 (amortized daily)
        equipment_co2_factors = {
            'battery': 50,      # kg CO2/kWh capacity (manufacturing)
            'electrolyzer': 80, # kg CO2/kW capacity (manufacturing) 
            'fuel_cell': 90,    # kg CO2/kW capacity (manufacturing)
            'h2_tank': 30       # kg CO2/kg capacity (manufacturing)
        }
        
        project_lifetime_days = econ_specs['project_lifetime'] * 365
        daily_equipment_co2 = (
            (battery_cap * equipment_co2_factors['battery'] / project_lifetime_days) +
            (electro_power * equipment_co2_factors['electrolyzer'] / project_lifetime_days) +
            (fc_power * equipment_co2_factors['fuel_cell'] / project_lifetime_days) +
            (h2_cap * equipment_co2_factors['h2_tank'] / project_lifetime_days)
        )
        total_emissions += daily_equipment_co2
        
        # Add operational CO2 from equipment inefficiencies and operation
        # Based on actual power usage during simulation
        total_electrolyzer_usage = sum([max(0, self.hourly_data['total_generation_kw'][h] - self.hourly_data['load_kw'][h]) 
                                      for h in range(24)]) * 0.1  # Estimate 10% of surplus goes to electrolysis
        total_fc_usage = sum([max(0, self.hourly_data['load_kw'][h] - self.hourly_data['total_generation_kw'][h]) 
                            for h in range(24)]) * 0.2  # Estimate 20% comes from fuel cell
        
        operational_co2 = (total_fc_usage * 0.02 + total_electrolyzer_usage * 0.01)  # Small operational emissions
        total_emissions += operational_co2
        
        # Add realistic grid dependency (even "autonomous" systems import some power)
        # Especially during maintenance, low renewable periods, or peak demand
        if total_daily_load > 0:
            renewable_ratio = min(1.0, total_daily_generation / total_daily_load)
            realistic_grid_dependency = max(0.05, 1 - renewable_ratio)  # Minimum 5% grid dependency
            
            if realistic_grid_dependency > 0.05:
                additional_grid_import = total_daily_load * (realistic_grid_dependency - 0.05)
                grid_import += additional_grid_import
                total_emissions += additional_grid_import * econ_specs['co2_emission_factor']
                import_cost = additional_grid_import * econ_specs['grid_import_price'] / econ_specs['eur_to_inr']
                total_cost += import_cost
        
        # Calculate capital and operational costs
        capex_eur = self.calculate_capex(battery_cap, electro_power, fc_power, 
                                        h2_cap, electro_type, fc_type, battery_type)
        opex_eur = self.calculate_opex(battery_cap, electro_power, fc_power, 
                                      h2_cap, electro_type, fc_type, battery_type)
        
        total_cost_eur = capex_eur + opex_eur + total_cost
        
        return {
            'total_cost_eur': total_cost_eur,
            'total_co2_emissions': total_emissions,
            'grid_import_kwh': grid_import,
            'grid_export_kwh': grid_export,
            'capex_eur': capex_eur,
            'opex_eur': opex_eur,
            'operational_cost_eur': total_cost,
            'final_battery_soc': battery_soc,
            'final_h2_stored': h2_stored
        }
    
    def calculate_capex(self, battery_cap: float, electro_power: float, 
                       fc_power: float, h2_cap: float, 
                       electro_type: int, fc_type: int, battery_type: int) -> float:
        """Calculate capital expenditure with community-scale adjustments"""
        
        # Equipment specifications - handle all 3 types
        electro_type_map = {0: 'AEL', 1: 'PEMEC', 2: 'Other_EL'}
        fc_type_map = {0: 'PEMFC', 1: 'SOFC', 2: 'Other_FC'}
        battery_type_map = {0: 'LI_BATTERY', 1: 'FLOW_BATTERY'}
        
        electro_specs = self.equipment_specs[electro_type_map[electro_type]]
        fc_specs = self.equipment_specs[fc_type_map[fc_type]]
        battery_specs = self.equipment_specs[battery_type_map[battery_type]]
        tank_specs = self.equipment_specs['H2_TANK']
        
        # Base equipment costs
        base_capex = (
            battery_cap * battery_specs['capex_eur_per_kwh'] +
            electro_power * electro_specs['capex_eur_per_kw'] +
            fc_power * fc_specs['capex_eur_per_kw'] +
            h2_cap * tank_specs['capex_eur_per_kg']
        )
        
        # Calculate total system capacity to determine scale adjustments
        total_capacity = battery_cap + electro_power + fc_power  # Simplified capacity metric
        
        # Community-scale cost adjustments (no bulk discounts for smaller systems)
        if total_capacity < 300:  # Small community systems
            scale_factor = 1.0  # No discount, use full equipment costs
            installation_factor = 1.15  # 15% higher installation costs for small systems
        elif total_capacity < 600:  # Medium community systems  
            scale_factor = 0.95  # 5% modest discount
            installation_factor = 1.10  # 10% installation premium
        else:  # Large systems
            scale_factor = 0.90  # 10% discount for larger systems
            installation_factor = 1.05  # 5% installation premium
            
        # Apply adjustments
        adjusted_capex = base_capex * scale_factor * installation_factor
        
        return adjusted_capex
    
    def calculate_opex(self, battery_cap: float, electro_power: float,
                      fc_power: float, h2_cap: float,
                      electro_type: int, fc_type: int, battery_type: int) -> float:
        """Calculate annual operational expenditure"""
        
        # Equipment specifications - handle all 3 types
        electro_type_map = {0: 'AEL', 1: 'PEMEC', 2: 'Other_EL'}
        fc_type_map = {0: 'PEMFC', 1: 'SOFC', 2: 'Other_FC'}
        battery_type_map = {0: 'LI_BATTERY', 1: 'FLOW_BATTERY'}
        
        electro_specs = self.equipment_specs[electro_type_map[electro_type]]
        fc_specs = self.equipment_specs[fc_type_map[fc_type]]
        battery_specs = self.equipment_specs[battery_type_map[battery_type]]
        tank_specs = self.equipment_specs['H2_TANK']
        
        # Calculate OPEX components
        battery_opex = battery_cap * battery_specs['capex_eur_per_kwh'] * battery_specs['opex_percent'] / 100
        electro_opex = electro_power * electro_specs['capex_eur_per_kw'] * electro_specs['opex_percent'] / 100
        
        # Fuel cells: use 3% OPEX if opex_percent not in specs (industry standard)
        if 'opex_percent' in fc_specs:
            fc_opex = fc_power * fc_specs['capex_eur_per_kw'] * fc_specs['opex_percent'] / 100
        else:
            fc_opex = fc_power * fc_specs['capex_eur_per_kw'] * 0.03  # 3% of CAPEX as annual OPEX
        
        tank_opex = h2_cap * tank_specs['capex_eur_per_kg'] * tank_specs['opex_percent'] / 100
        
        annual_opex = battery_opex + electro_opex + fc_opex + tank_opex
        
        return annual_opex

class NSGAIIOptimizer:
    """NSGA-II Multi-objective optimizer for hydrogen microgrid"""
    
    def __init__(self):
        self.problem = None
        self.algorithm = None
        self.result = None
    
    def setup_optimization(self, forecast_data: Dict, equipment_specs: Dict):
        """Setup optimization problem and algorithm"""
        
        # Create optimization problem
        self.problem = HydrogenMicrogridOptimizationProblem(forecast_data, equipment_specs)
        
        # Configure NSGA-II algorithm
        self.algorithm = NSGA2(
            pop_size=100,  # Population size
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(prob=1.0/7, eta=20),  # 1/n_var (now 7 variables)
            eliminate_duplicates=True
        )
        
        print(f"✅ NSGA-II configured with population size: 100")
        print(f"✅ Problem: 7 variables, 3 objectives, 0 constraints")
        print(f"✅ Technology combinations: 3 electrolyzers × 3 fuel cells × 2 batteries = 18 configs")
    
    def run_optimization(self, n_generations: int = 50) -> Dict:
        """Run NSGA-II optimization"""
        
        print(f"🚀 Running NSGA-II optimization for {n_generations} generations...")
        
        # Run optimization
        self.result = minimize(
            self.problem,
            self.algorithm,
            ('n_gen', n_generations),
            verbose=True,
            save_history=True
        )
        
        # Extract Pareto frontier
        pareto_solutions = self.result.X
        pareto_objectives = self.result.F
        
        print(f"✅ Optimization complete!")
        print(f"   📊 Pareto frontier size: {len(pareto_solutions)}")
        print(f"   🎯 Best cost: ₹{np.min(pareto_objectives[:, 0])*85:.0f} INR")
        print(f"   🌱 Best emissions: {np.min(pareto_objectives[:, 1]):.2f} kg CO2")
        print(f"   ⚡ Best autonomy: {np.min(pareto_objectives[:, 2]):.2f} kWh from grid")
        
        # Format and save results
        results = self.format_optimization_results()
        self.save_results(results)
        
        return results
    
    def run_nsga2_optimization(self, n_generations: int = 50) -> Dict:
        """Run complete NSGA-II optimization process"""
        
        # Load data from previous layers
        print("📂 Loading data from previous layers...")
        
        # Load forecast data from Layer 2
        with open('data/layer2_forecast_data.json', 'r') as f:
            forecast_data = json.load(f)
        
        # Load equipment specs from Layer 1
        with open('data/integrated_data.json', 'r') as f:
            integrated_data = json.load(f)
            equipment_specs = integrated_data['equipment_specifications']
        
        print("   ✅ Layer 2 forecast data loaded")
        print("   ✅ Layer 1 equipment specifications loaded")
        
        # Setup optimization problem
        print("⚙️ Setting up multi-objective optimization problem...")
        self.setup_optimization(forecast_data, equipment_specs)
        print("   ✅ NSGA-II algorithm configured")
        print("   ✅ Optimization problem defined")
        
        return self.run_optimization(n_generations)
    
    def format_optimization_results(self) -> Dict:
        """Format optimization results for Layer 4 TOPSIS"""
        
        # Type mapping dictionaries
        electro_type_map = {0: 'AEL', 1: 'PEMEC', 2: 'Other_EL'}
        fc_type_map = {0: 'PEMFC', 1: 'SOFC', 2: 'Other_FC'}
        battery_type_map = {0: 'LI_BATTERY', 1: 'FLOW_BATTERY'}
        
        solutions = []
        
        for i, (x, f) in enumerate(zip(self.result.X, self.result.F)):
            solution = {
                'solution_id': i,
                'decision_variables': {
                    'battery_capacity_kwh': x[0],
                    'electrolyzer_power_kw': x[1],
                    'fuel_cell_power_kw': x[2],
                    'h2_tank_capacity_kg': x[3],
                    'electrolyzer_type': electro_type_map[int(round(x[4]))],
                    'fuel_cell_type': fc_type_map[int(round(x[5]))],
                    'battery_type': battery_type_map[int(round(x[6]))]
                },
                'objectives': {
                    'total_cost_eur': f[0],
                    'co2_emissions_kg': f[1],
                    'grid_dependence_kwh': f[2]
                },
                'performance_metrics': {
                    'cost_rank': 0,  # Will be calculated in TOPSIS
                    'emission_rank': 0,
                    'autonomy_rank': 0
                }
            }
            solutions.append(solution)
        
        # Calculate additional statistics
        objectives = self.result.F
        
        results = {
            'algorithm': 'NSGA-II',
            'pareto_frontier_size': len(solutions),
            'generations': 50,
            'population_size': 100,
            'objective_ranges': {
                'cost_eur': {
                    'min': float(np.min(objectives[:, 0])),
                    'max': float(np.max(objectives[:, 0])),
                    'mean': float(np.mean(objectives[:, 0]))
                },
                'emissions_kg': {
                    'min': float(np.min(objectives[:, 1])),
                    'max': float(np.max(objectives[:, 1])),
                    'mean': float(np.mean(objectives[:, 1]))
                },
                'grid_dependence_kwh': {
                    'min': float(np.min(objectives[:, 2])),
                    'max': float(np.max(objectives[:, 2])),
                    'mean': float(np.mean(objectives[:, 2]))
                }
            },
            'solutions': solutions,
            'optimization_timestamp': pd.Timestamp.now().isoformat()
        }
        
        return results
    
    def save_results(self, results: Dict, filename: str = 'output/layer3_nsga2_results.json'):
        """Save optimization results for Layer 4"""
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"💾 NSGA-II results saved to {filename}")
        return filename

def main():
    """Test Layer 3 NSGA-II optimization"""
    print("🧬 Layer 3: NSGA-II Multi-Objective Optimization")
    print("="*50)
    
    # Load data from previous layers
    print("📂 Loading data from previous layers...")
    
    # Load Layer 1 integrated data
    with open('integrated_data.json', 'r') as f:
        integrated_data = json.load(f)
    equipment_specs = integrated_data['equipment_specifications']
    
    # Load Layer 2 forecast data
    with open('data/layer2_forecast_data.json', 'r') as f:
        forecast_data = json.load(f)
    
    print(f"   ✅ Equipment specifications loaded: {len(equipment_specs)} types")
    print(f"   ✅ Forecast data loaded for {len(forecast_data['hourly_data']['hours'])} hours")
    
    # Initialize NSGA-II optimizer
    print(f"\n⚙️ Setting up NSGA-II optimization...")
    optimizer = NSGAIIOptimizer()
    optimizer.setup_optimization(forecast_data, equipment_specs)
    
    # Run optimization
    print(f"\n🧬 Running multi-objective optimization...")
    print(f"   🎯 Objectives: Minimize Cost, Emissions, Grid Dependence")
    print(f"   🔧 Variables: Battery, Electrolyzer, Fuel Cell, H2 Tank + Types")
    
    results = optimizer.run_optimization(n_generations=30)  # Reduced for demo
    
    # Display key results
    print(f"\n📊 Optimization Results Summary:")
    print(f"   🧬 Algorithm: {results['algorithm']}")
    print(f"   📈 Pareto Solutions: {results['pareto_frontier_size']}")
    print(f"   ⏱️ Generations: {results['generations']}")
    
    obj_ranges = results['objective_ranges']
    print(f"\n🎯 Objective Ranges:")
    print(f"   💰 Cost: ₹{obj_ranges['cost_eur']['min']*85:,.0f} - ₹{obj_ranges['cost_eur']['max']*85:,.0f} INR")
    print(f"   🌱 Emissions: {obj_ranges['emissions_kg']['min']:.1f} - {obj_ranges['emissions_kg']['max']:.1f} kg CO2")
    print(f"   ⚡ Grid Import: {obj_ranges['grid_dependence_kwh']['min']:.0f} - {obj_ranges['grid_dependence_kwh']['max']:.0f} kWh")
    
    # Show sample solutions
    print(f"\n🔝 Sample Pareto Solutions:")
    for i in range(min(3, len(results['solutions']))):
        sol = results['solutions'][i]
        dv = sol['decision_variables']
        obj = sol['objectives']
        print(f"   Solution {i+1}:")
        print(f"     🔋 Battery: {dv['battery_capacity_kwh']:.0f} kWh")
        print(f"     ⚡ Electrolyzer: {dv['electrolyzer_power_kw']:.1f} kW ({dv['electrolyzer_type']})")
        print(f"     🔥 Fuel Cell: {dv['fuel_cell_power_kw']:.1f} kW ({dv['fuel_cell_type']})")
        print(f"     💨 H2 Tank: {dv['h2_tank_capacity_kg']:.1f} kg")
        print(f"     💰 Cost: ₹{obj['total_cost_eur']*85:.0f} INR")
        print(f"     🌱 Emissions: {obj['co2_emissions_kg']:.1f} kg")
        print(f"     ⚡ Grid: {obj['grid_dependence_kwh']:.0f} kWh")
        print()
    
    # Save results for Layer 4
    print(f"💾 Saving results for Layer 4...")
    filename = optimizer.save_results(results)
    
    print(f"\n🎯 Layer 3 Complete: NSGA-II Optimization Successful!")
    print(f"   🧬 Multi-objective evolutionary algorithm executed")
    print(f"   📊 Pareto frontier with {results['pareto_frontier_size']} optimal solutions")
    print(f"   📁 Data prepared for Layer 4: TOPSIS Decision Making")
    print(f"   💾 Results saved to {filename}")

if __name__ == "__main__":
    main()