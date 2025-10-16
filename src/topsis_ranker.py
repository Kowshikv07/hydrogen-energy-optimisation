"""
TOPSIS Ranker Module
====================
Multi-criteria decision making using TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution).
Ranks Pareto-optimal solutions based on user-defined criteria weights.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any


class TOPSISRanker:
    """
    TOPSIS-based ranking of optimization solutions.
    """
    
    def __init__(self, solutions: List[Dict], weights: Dict[str, float]):
        """
        Initialize TOPSIS ranker with solutions and criteria weights.
        
        Args:
            solutions: List of Pareto-optimal solutions from NSGA-II
            weights: Dictionary with criteria weights:
                - 'cost': Weight for cost criterion (0-1)
                - 'emissions': Weight for emissions criterion (0-1)
                - 'grid': Weight for grid dependence criterion (0-1)
                Note: Weights will be normalized to sum to 1.0
        """
        self.solutions = solutions
        self.weights = self._normalize_weights(weights)
        self.ranked_solutions = None
        
        print(f"📊 TOPSIS Ranker initialized")
        print(f"   Solutions: {len(solutions)}")
        print(f"   Weights: Cost={self.weights['cost']:.2f}, "
              f"Emissions={self.weights['emissions']:.2f}, "
              f"Grid={self.weights['grid']:.2f}")
    
    def _normalize_weights(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Normalize weights to sum to 1.0."""
        total = weights['cost'] + weights['emissions'] + weights['grid']
        
        if total == 0:
            # Default equal weights
            return {'cost': 1/3, 'emissions': 1/3, 'grid': 1/3}
        
        return {
            'cost': weights['cost'] / total,
            'emissions': weights['emissions'] / total,
            'grid': weights['grid'] / total
        }
    
    def rank(self) -> List[Dict]:
        """
        Rank solutions using TOPSIS algorithm.
        
        Returns:
            List of solutions sorted by TOPSIS score (best first)
        """
        print(f"🔢 Ranking {len(self.solutions)} solutions using TOPSIS...")
        
        # Extract objectives matrix
        n_solutions = len(self.solutions)
        objectives = np.zeros((n_solutions, 3))
        
        for i, sol in enumerate(self.solutions):
            objectives[i, 0] = sol['total_cost_eur']         # Minimize cost
            objectives[i, 1] = sol['co2_emissions_kg']       # Minimize emissions
            objectives[i, 2] = sol['grid_import_kwh']        # Minimize grid (= maximize self-sufficiency)
        
        # Step 1: Normalize decision matrix
        normalized = objectives / np.sqrt((objectives ** 2).sum(axis=0))
        
        # Step 2: Apply weights
        weights_array = np.array([
            self.weights['cost'],
            self.weights['emissions'],
            self.weights['grid']
        ])
        weighted = normalized * weights_array
        
        # Step 3: Determine ideal and negative-ideal solutions
        # All objectives are to be minimized (lower is better)
        # Cost: Lower is better
        # Emissions: Lower is better  
        # Grid Import: Lower is better (= higher self-sufficiency)
        ideal_best = weighted.min(axis=0)
        ideal_worst = weighted.max(axis=0)
        
        # Step 4: Calculate separation measures
        separation_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
        separation_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))
        
        # Step 5: Calculate TOPSIS scores
        topsis_scores = separation_worst / (separation_best + separation_worst)
        
        # Add scores to solutions and sort
        ranked_solutions = []
        for i, sol in enumerate(self.solutions):
            sol_with_score = sol.copy()
            sol_with_score['topsis_score'] = float(topsis_scores[i])
            sol_with_score['rank'] = 0  # Will be updated after sorting
            ranked_solutions.append(sol_with_score)
        
        # Sort by TOPSIS score (descending)
        ranked_solutions.sort(key=lambda x: x['topsis_score'], reverse=True)
        
        # Assign ranks
        for i, sol in enumerate(ranked_solutions):
            sol['rank'] = i + 1
        
        self.ranked_solutions = ranked_solutions
        
        # Print results
        best_solution = ranked_solutions[0]
        print(f"✅ Ranking complete!")
        print(f"   🥇 Best solution (Rank 1):")
        print(f"      TOPSIS Score: {best_solution['topsis_score']:.4f}")
        print(f"      Cost: ₹{best_solution['total_cost_eur'] * 85:,.0f}")
        print(f"      Emissions: {best_solution['co2_emissions_kg']:.2f} kg CO2")
        print(f"      Grid Import: {best_solution['grid_import_kwh']:.2f} kWh")
        print(f"      Battery: {best_solution['battery_capacity_kwh']:.0f} kWh ({best_solution['battery_type']})")
        print(f"      Electrolyzer: {best_solution['electrolyzer_power_kw']:.0f} kW ({best_solution['electrolyzer_type']})")
        print(f"      Fuel Cell: {best_solution['fuel_cell_power_kw']:.0f} kW ({best_solution['fuel_cell_type']})")
        print(f"      H2 Tank: {best_solution['h2_tank_capacity_kg']:.0f} kg")
        
        return ranked_solutions
    
    def get_best_solution(self) -> Dict:
        """
        Get the best-ranked solution.
        
        Returns:
            Best solution dictionary
        """
        if self.ranked_solutions is None:
            raise ValueError("Solutions not ranked. Call rank() first.")
        
        return self.ranked_solutions[0]
    
    def get_top_n_solutions(self, n: int = 5) -> List[Dict]:
        """
        Get top N ranked solutions.
        
        Args:
            n: Number of top solutions to return
            
        Returns:
            List of top N solutions
        """
        if self.ranked_solutions is None:
            raise ValueError("Solutions not ranked. Call rank() first.")
        
        return self.ranked_solutions[:n]
    
    def save_results(self, filepath: str = 'output/ranked_solutions.json'):
        """
        Save ranked solutions to file.
        
        Args:
            filepath: Path to save JSON file
        """
        if self.ranked_solutions is None:
            raise ValueError("Solutions not ranked. Call rank() first.")
        
        # Create output directory
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        # Save ranked solutions
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.ranked_solutions, f, indent=2)
        
        print(f"💾 Ranked solutions saved to: {filepath}")
    
    def save_ranking_summary(self, filepath: str = 'output/ranking_summary.txt'):
        """
        Save human-readable ranking summary.
        
        Args:
            filepath: Path to save text file
        """
        if self.ranked_solutions is None:
            raise ValueError("Solutions not ranked. Call rank() first.")
        
        # Create output directory
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        # Generate summary
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("TOPSIS RANKING SUMMARY\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Criteria Weights:\n")
            f.write(f"  Cost: {self.weights['cost']:.2%}\n")
            f.write(f"  Emissions: {self.weights['emissions']:.2%}\n")
            f.write(f"  Grid Dependence: {self.weights['grid']:.2%}\n\n")
            
            f.write(f"Total Solutions: {len(self.ranked_solutions)}\n\n")
            
            f.write("="*80 + "\n")
            f.write("TOP 10 SOLUTIONS\n")
            f.write("="*80 + "\n\n")
            
            for i, sol in enumerate(self.ranked_solutions[:10]):
                f.write(f"Rank {i+1} (TOPSIS Score: {sol['topsis_score']:.4f})\n")
                f.write(f"  Cost: ₹{sol['total_cost_eur'] * 85:,.0f} INR\n")
                f.write(f"  Emissions: {sol['co2_emissions_kg']:.2f} kg CO2\n")
                f.write(f"  Grid Import: {sol['grid_import_kwh']:.2f} kWh\n")
                f.write(f"  Battery: {sol['battery_capacity_kwh']:.0f} kWh ({sol['battery_type']})\n")
                f.write(f"  Electrolyzer: {sol['electrolyzer_power_kw']:.0f} kW ({sol['electrolyzer_type']})\n")
                f.write(f"  Fuel Cell: {sol['fuel_cell_power_kw']:.0f} kW ({sol['fuel_cell_type']})\n")
                f.write(f"  H2 Tank: {sol['h2_tank_capacity_kg']:.0f} kg\n")
                f.write("\n")
        
        print(f"📄 Ranking summary saved to: {filepath}")


if __name__ == "__main__":
    # Test TOPSIS ranker
    print("="*60)
    print("TESTING TOPSIS RANKER")
    print("="*60)
    
    # Create dummy solutions
    solutions = []
    for i in range(20):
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
    
    # Create ranker with weights
    weights = {
        'cost': 0.4,
        'emissions': 0.3,
        'grid': 0.3
    }
    
    ranker = TOPSISRanker(solutions, weights)
    
    # Rank solutions
    ranked = ranker.rank()
    
    print(f"\n{'='*60}")
    print("TOP 5 SOLUTIONS")
    print('='*60)
    
    for i, sol in enumerate(ranked[:5]):
        print(f"\nRank {i+1}:")
        print(f"  TOPSIS Score: {sol['topsis_score']:.4f}")
        print(f"  Cost: ₹{sol['total_cost_eur'] * 85:,.0f}")
        print(f"  Emissions: {sol['co2_emissions_kg']:.2f} kg CO2")
        print(f"  Grid: {sol['grid_import_kwh']:.2f} kWh")
