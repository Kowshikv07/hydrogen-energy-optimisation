"""
Layer 4: TOPSIS Decision Support System
Ranks Pareto frontier solutions and selects top 5 recommendations
"""

import numpy as np
import pandas as pd
import json
from typing import Dict, List, Tuple
from scipy.spatial.distance import euclidean

class TOPSISDecisionMaker:
    """TOPSIS algorithm for multi-criteria decision making"""
    
    def __init__(self):
        self.criteria_weights = None
        self.alternatives = None
        self.decision_matrix = None
        self.normalized_matrix = None
        self.weighted_matrix = None
        self.ideal_solution = None
        self.anti_ideal_solution = None
        self.scores = None
        
    def set_criteria_weights(self, cost_weight: float = 0.4, 
                           emission_weight: float = 0.3, 
                           autonomy_weight: float = 0.3) -> Dict:
        """Set criteria weights (must sum to 1.0)"""
        
        # Normalize weights to sum to 1.0
        total = cost_weight + emission_weight + autonomy_weight
        self.criteria_weights = {
            'cost': cost_weight / total,
            'emissions': emission_weight / total,
            'autonomy': autonomy_weight / total
        }
        
        print(f"📊 TOPSIS Criteria Weights:")
        print(f"   💰 Cost: {self.criteria_weights['cost']:.1%}")
        print(f"   🌱 Emissions: {self.criteria_weights['emissions']:.1%}")
        print(f"   ⚡ Autonomy: {self.criteria_weights['autonomy']:.1%}")
        
        return self.criteria_weights
    
    def prepare_decision_matrix(self, pareto_solutions: List[Dict]) -> np.ndarray:
        """Prepare decision matrix from Pareto solutions"""
        
        self.alternatives = pareto_solutions
        n_alternatives = len(pareto_solutions)
        
        # Create decision matrix (alternatives × criteria)
        self.decision_matrix = np.zeros((n_alternatives, 3))
        
        for i, solution in enumerate(pareto_solutions):
            objectives = solution['objectives']
            self.decision_matrix[i, 0] = objectives['total_cost_eur']
            self.decision_matrix[i, 1] = objectives['co2_emissions_kg']
            self.decision_matrix[i, 2] = objectives['grid_dependence_kwh']
        
        print(f"📋 Decision matrix prepared: {n_alternatives} alternatives × 3 criteria")
        print(f"   💰 Cost range: ₹{self.decision_matrix[:, 0].min()*85:.0f} - ₹{self.decision_matrix[:, 0].max()*85:.0f} INR")
        print(f"   🌱 Emission range: {self.decision_matrix[:, 1].min():.1f} - {self.decision_matrix[:, 1].max():.1f} kg")
        print(f"   ⚡ Grid range: {self.decision_matrix[:, 2].min():.0f} - {self.decision_matrix[:, 2].max():.0f} kWh")
        
        return self.decision_matrix
    
    def normalize_decision_matrix(self) -> np.ndarray:
        """Normalize decision matrix using vector normalization"""
        
        # Calculate the norm for each criterion
        norms = np.sqrt(np.sum(self.decision_matrix**2, axis=0))
        
        # Handle edge case where norm is 0 (all values are the same)
        norms = np.where(norms == 0, 1, norms)
        
        # Normalize each element
        self.normalized_matrix = self.decision_matrix / norms
        
        print(f"✅ Decision matrix normalized using vector normalization")
        return self.normalized_matrix
    
    def calculate_weighted_matrix(self) -> np.ndarray:
        """Apply criteria weights to normalized matrix"""
        
        weights = np.array([
            self.criteria_weights['cost'],
            self.criteria_weights['emissions'], 
            self.criteria_weights['autonomy']
        ])
        
        self.weighted_matrix = self.normalized_matrix * weights
        
        print(f"✅ Weighted decision matrix calculated")
        return self.weighted_matrix
    
    def determine_ideal_solutions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Determine positive and negative ideal solutions"""
        
        # For minimization problems, ideal is minimum, anti-ideal is maximum
        self.ideal_solution = np.min(self.weighted_matrix, axis=0)
        self.anti_ideal_solution = np.max(self.weighted_matrix, axis=0)
        
        print(f"🎯 Ideal solutions determined:")
        print(f"   ✅ Positive ideal (best): {self.ideal_solution}")
        print(f"   ❌ Negative ideal (worst): {self.anti_ideal_solution}")
        
        return self.ideal_solution, self.anti_ideal_solution
    
    def calculate_distances_and_scores(self) -> np.ndarray:
        """Calculate distances to ideal solutions and TOPSIS scores"""
        
        n_alternatives = len(self.alternatives)
        
        # Calculate distances to positive and negative ideal solutions
        d_positive = np.zeros(n_alternatives)
        d_negative = np.zeros(n_alternatives)
        
        for i in range(n_alternatives):
            d_positive[i] = euclidean(self.weighted_matrix[i], self.ideal_solution)
            d_negative[i] = euclidean(self.weighted_matrix[i], self.anti_ideal_solution)
        
        # Calculate TOPSIS scores (closeness to ideal solution)
        # Handle edge case where both distances are 0 (single solution or identical solutions)
        denominator = d_positive + d_negative
        self.scores = np.where(denominator == 0, 1.0, d_negative / denominator)
        
        print(f"📊 TOPSIS scores calculated:")
        print(f"   🏆 Best score: {np.max(self.scores):.4f}")
        print(f"   📉 Worst score: {np.min(self.scores):.4f}")
        print(f"   📈 Average score: {np.mean(self.scores):.4f}")
        
        return self.scores
    
    def rank_solutions(self) -> List[Dict]:
        """Rank solutions by TOPSIS scores and return top alternatives"""
        
        # Get ranking indices (descending order of scores)
        ranking_indices = np.argsort(self.scores)[::-1]
        
        ranked_solutions = []
        
        for rank, idx in enumerate(ranking_indices):
            solution = self.alternatives[idx].copy()
            solution['topsis_rank'] = rank + 1
            solution['topsis_score'] = float(self.scores[idx])
            solution['distance_to_ideal'] = float(euclidean(
                self.weighted_matrix[idx], self.ideal_solution))
            solution['distance_to_anti_ideal'] = float(euclidean(
                self.weighted_matrix[idx], self.anti_ideal_solution))
            
            # Add performance indicators
            objectives = solution['objectives']
            total_obj = np.array([objectives['total_cost_eur'], 
                                objectives['co2_emissions_kg'],
                                objectives['grid_dependence_kwh']])
            
            solution['performance_indicators'] = {
                'cost_percentile': self.calculate_percentile(total_obj[0], self.decision_matrix[:, 0]),
                'emission_percentile': self.calculate_percentile(total_obj[1], self.decision_matrix[:, 1]),
                'autonomy_percentile': 100 - self.calculate_percentile(total_obj[2], self.decision_matrix[:, 2])  # Flip for autonomy
            }
            
            ranked_solutions.append(solution)
        
        print(f"🏆 Solutions ranked by TOPSIS scores")
        return ranked_solutions
    
    def calculate_percentile(self, value: float, data: np.ndarray) -> float:
        """Calculate percentile rank of a value in dataset"""
        return float(np.sum(data <= value) / len(data) * 100)
    
    def select_top_solutions(self, ranked_solutions: List[Dict], top_k: int = 5) -> List[Dict]:
        """Select top K solutions with explanations"""
        
        top_solutions = ranked_solutions[:top_k]
        
        # Add detailed explanations for top solutions
        for i, solution in enumerate(top_solutions):
            explanation = self.generate_solution_explanation(solution, i+1)
            solution['explanation'] = explanation
            solution['recommendation_category'] = self.categorize_solution(solution)
        
        print(f"🔝 Top {top_k} solutions selected with explanations")
        return top_solutions
    
    def generate_solution_explanation(self, solution: Dict, rank: int) -> str:
        """Generate detailed explanation for a solution"""
        
        dv = solution['decision_variables']
        obj = solution['objectives']
        perf = solution['performance_indicators']
        score = solution['topsis_score']
        
        explanation = f"""
Rank {rank} Solution (TOPSIS Score: {score:.4f})

SYSTEM CONFIGURATION:
• Battery Storage: {dv['battery_capacity_kwh']:.0f} kWh
• Electrolyzer: {dv['electrolyzer_power_kw']:.1f} kW ({dv['electrolyzer_type']})
• Fuel Cell: {dv['fuel_cell_power_kw']:.1f} kW ({dv['fuel_cell_type']})
• Hydrogen Tank: {dv['h2_tank_capacity_kg']:.1f} kg

PERFORMANCE METRICS:
• Total Cost: ₹{obj['total_cost_eur']*85:.0f} INR ({perf['cost_percentile']:.0f}th percentile)
• CO2 Emissions: {obj['co2_emissions_kg']:.1f} kg ({perf['emission_percentile']:.0f}th percentile)
• Grid Independence: {(100-perf['autonomy_percentile']):.0f}% grid dependence ({perf['autonomy_percentile']:.0f}th percentile autonomy)

WHY THIS SOLUTION RANKS #{rank}:
• Distance to ideal solution: {solution['distance_to_ideal']:.6f}
• Distance from worst solution: {solution['distance_to_anti_ideal']:.6f}
• Balanced performance across all criteria with weighted optimization
        """.strip()
        
        return explanation
    
    def categorize_solution(self, solution: Dict) -> str:
        """Categorize solution based on its characteristics"""
        
        perf = solution['performance_indicators']
        
        if perf['cost_percentile'] <= 25:
            return "Cost-Optimized"
        elif perf['emission_percentile'] <= 25:
            return "Environment-Focused"
        elif perf['autonomy_percentile'] >= 75:
            return "Autonomy-Maximized"
        elif all(25 <= p <= 75 for p in perf.values()):
            return "Balanced"
        else:
            return "Specialized"
    
    def run_topsis_analysis(self, pareto_solutions: List[Dict] = None, 
                           cost_weight: float = 0.4,
                           emission_weight: float = 0.3,
                           autonomy_weight: float = 0.3,
                           top_k: int = 5) -> Dict:
        """Complete TOPSIS analysis pipeline"""
        
        # If no solutions provided, load from Layer 3 results
        if pareto_solutions is None:
            print(f"📂 Loading Pareto solutions from Layer 3...")
            with open('output/layer3_nsga2_results.json', 'r') as f:
                nsga2_results = json.load(f)
            pareto_solutions = nsga2_results['solutions']
            print(f"   ✅ Loaded {len(pareto_solutions)} Pareto solutions")
        
        print(f"🎯 Running TOPSIS multi-criteria decision analysis...")
        
        # Step 1: Set criteria weights
        self.set_criteria_weights(cost_weight, emission_weight, autonomy_weight)
        
        # Step 2: Prepare decision matrix
        self.prepare_decision_matrix(pareto_solutions)
        
        # Step 3: Normalize decision matrix
        self.normalize_decision_matrix()
        
        # Step 4: Calculate weighted matrix
        self.calculate_weighted_matrix()
        
        # Step 5: Determine ideal solutions
        self.determine_ideal_solutions()
        
        # Step 6: Calculate distances and scores
        self.calculate_distances_and_scores()
        
        # Step 7: Rank solutions
        ranked_solutions = self.rank_solutions()
        
        # Step 8: Select top solutions
        top_solutions = self.select_top_solutions(ranked_solutions, top_k)
        
        # Prepare results
        results = {
            'algorithm': 'TOPSIS',
            'criteria_weights': self.criteria_weights,
            'total_alternatives_evaluated': len(pareto_solutions),
            'top_k_selected': top_k,
            'ideal_solution': self.ideal_solution.tolist(),
            'anti_ideal_solution': self.anti_ideal_solution.tolist(),
            'top_solutions': top_solutions,
            'all_ranked_solutions': ranked_solutions,
            'score_statistics': {
                'max_score': float(np.max(self.scores)),
                'min_score': float(np.min(self.scores)),
                'mean_score': float(np.mean(self.scores)),
                'std_score': float(np.std(self.scores))
            },
            'analysis_timestamp': pd.Timestamp.now().isoformat()
        }
        
        return results
    
    def save_results(self, results: Dict, filename: str = 'output/layer4_topsis_results.json'):
        """Save TOPSIS results for Layer 5"""
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"💾 TOPSIS results saved to {filename}")
        return filename

def main():
    """Test Layer 4 TOPSIS decision making"""
    print("🎯 Layer 4: TOPSIS Decision Support System")
    print("="*50)
    
    # Load NSGA-II results from Layer 3
    print("📂 Loading NSGA-II results from Layer 3...")
    with open('output/layer3_nsga2_results.json', 'r') as f:
        nsga2_results = json.load(f)
    
    pareto_solutions = nsga2_results['solutions']
    print(f"   ✅ Loaded {len(pareto_solutions)} Pareto-optimal solutions")
    
    # Initialize TOPSIS analyzer
    print(f"\n⚙️ Initializing TOPSIS decision maker...")
    topsis = TOPSISDecisionMaker()
    
    # Get user preferences for criteria weights
    print(f"\n📝 Configure decision criteria weights:")
    print(f"   (Weights will be normalized to sum to 1.0)")
    
    try:
        cost_weight = float(input("💰 Cost importance (0-10): ") or "4")
        emission_weight = float(input("🌱 Environmental importance (0-10): ") or "3")
        autonomy_weight = float(input("⚡ Energy autonomy importance (0-10): ") or "3")
    except:
        # Default weights if input fails
        cost_weight, emission_weight, autonomy_weight = 4, 3, 3
        print(f"   📝 Using default weights: Cost=4, Environment=3, Autonomy=3")
    
    # Run TOPSIS analysis
    print(f"\n🎯 Running comprehensive TOPSIS analysis...")
    results = topsis.run_topsis_analysis(
        pareto_solutions, 
        cost_weight=cost_weight,
        emission_weight=emission_weight, 
        autonomy_weight=autonomy_weight,
        top_k=5
    )
    
    # Display results
    print(f"\n📊 TOPSIS Analysis Results:")
    print(f"   🎯 Algorithm: {results['algorithm']}")
    print(f"   📈 Alternatives Evaluated: {results['total_alternatives_evaluated']}")
    print(f"   🏆 Top Solutions Selected: {results['top_k_selected']}")
    
    # Show score statistics
    stats = results['score_statistics']
    print(f"\n📈 Score Distribution:")
    print(f"   🏆 Best Score: {stats['max_score']:.4f}")
    print(f"   📉 Worst Score: {stats['min_score']:.4f}")
    print(f"   📊 Average Score: {stats['mean_score']:.4f}")
    print(f"   📏 Standard Deviation: {stats['std_score']:.4f}")
    
    # Display top 3 solutions
    print(f"\n🏆 TOP 3 RECOMMENDED SOLUTIONS:")
    print("="*50)
    
    for i, solution in enumerate(results['top_solutions'][:3]):
        dv = solution['decision_variables']
        obj = solution['objectives']
        
        print(f"\n🥇 RANK {i+1} - {solution['recommendation_category']} Solution")
        print(f"   TOPSIS Score: {solution['topsis_score']:.4f}")
        print(f"   🔋 Battery: {dv['battery_capacity_kwh']:.0f} kWh")
        print(f"   ⚡ Electrolyzer: {dv['electrolyzer_power_kw']:.1f} kW ({dv['electrolyzer_type']})")
        print(f"   🔥 Fuel Cell: {dv['fuel_cell_power_kw']:.1f} kW ({dv['fuel_cell_type']})")
        print(f"   💨 H2 Tank: {dv['h2_tank_capacity_kg']:.1f} kg")
        print(f"   💰 Total Cost: ₹{obj['total_cost_eur']*85:.0f} INR")
        print(f"   🌱 CO2 Emissions: {obj['co2_emissions_kg']:.1f} kg")
        print(f"   ⚡ Grid Import: {obj['grid_dependence_kwh']:.0f} kWh")
        
        perf = solution['performance_indicators']
        print(f"   📊 Performance: Cost {perf['cost_percentile']:.0f}%ile, "
              f"Emission {perf['emission_percentile']:.0f}%ile, "
              f"Autonomy {perf['autonomy_percentile']:.0f}%ile")
    
    # Save results for Layer 5
    print(f"\n💾 Saving results for Layer 5...")
    filename = topsis.save_results(results)
    
    print(f"\n🎯 Layer 4 Complete: TOPSIS Decision Making Successful!")
    print(f"   🎯 Multi-criteria decision analysis completed")
    print(f"   🏆 Top 5 solutions selected and ranked")
    print(f"   📋 Detailed explanations generated for each solution")
    print(f"   📁 Data prepared for Layer 5: Explainability Suite")
    print(f"   💾 Results saved to {filename}")

if __name__ == "__main__":
    main()