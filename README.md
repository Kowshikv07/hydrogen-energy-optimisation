# Hydrogen-Based Microgrid Optimization System

## 📋 Project Overview

This project implements an intelligent, multi-objective optimization system for designing and operating hydrogen-based microgrids with renewable energy sources. The system uses a **5-layer architecture** combining machine learning, optimization algorithms, and multi-criteria decision making.

### System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   USER INTERFACE (LAYER 0)                  │
│              Interactive Configuration Input                │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│                  DATA LOADING (LAYER 1)                     │
│              NASA POWER Meteorological Data                 │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│              LSTM FORECASTING (LAYER 2)                     │
│         Seq2Seq LSTM: 24-hour Weather Prediction            │
│    R²=0.8834, MAE=9.51 kW, RMSE=17.25 kW                   │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│           POWER CALCULATION (LAYER 2.5)                     │
│      Convert Weather → Solar/Wind Power Generation          │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│          NSGA-II OPTIMIZATION (LAYER 3)                     │
│    Multi-objective: Cost, Emissions, Grid Dependence        │
│             Output: 100 Pareto Solutions                    │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│              TOPSIS RANKING (LAYER 4)                       │
│         Multi-criteria Decision Making                      │
│            Output: Best Solution Selected                   │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│          OPERATION SIMULATION (LAYER 5)                     │
│         Hour-by-hour Microgrid Operation                    │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│          RESULTS VISUALIZATION (LAYER 6)                    │
│      7 Plots + Dashboard + 2 Reports = 10 Files             │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Required packages: numpy, pandas, matplotlib, torch, pymoo, scikit-learn

### Installation & Usage

```bash
# Navigate to project directory
cd prj_final

# Install dependencies
pip install numpy pandas matplotlib torch pymoo scikit-learn

# Run the system
python main.py
```

The system will:
1. ✅ Welcome you and collect configuration interactively
2. ✅ Load NASA POWER meteorological data
3. ✅ Generate 24-hour weather forecast using Seq2Seq LSTM
4. ✅ Convert weather to power generation
5. ✅ Run NSGA-II optimization (100 Pareto solutions)
6. ✅ Rank solutions using TOPSIS
7. ✅ Simulate hour-by-hour operation
8. ✅ Generate 10 visualization files

**Total execution time:** ~2-5 minutes

**Output:** 13 files in `output/` directory

---

## 📁 Project Structure

```
prj_final/
├── main.py                              # 🎯 START HERE - Main entry point
│
├── src/                                 # 📦 Modular source code
│   ├── user_interface.py               # Interactive input collection
│   ├── data_loader.py                  # NASA POWER data loading
│   ├── lstm_forecaster.py              # Weather forecasting (Seq2Seq LSTM)
│   ├── power_calculator.py             # Weather → Power conversion
│   ├── nsga2_optimizer.py              # Multi-objective optimization
│   ├── topsis_ranker.py                # Solution ranking
│   ├── operation_simulator.py          # Operation simulation
│   ├── results_visualizer.py           # Visualization & reports
│   └── utils.py                        # Utility functions
│
├── model/                               # 🧠 Trained ML models
│   ├── weather_lstm_model.pth          # Seq2Seq LSTM (R²=0.8834)
│   ├── scaler_X.pkl                    # Input scaler
│   └── scaler_y.pkl                    # Output scaler
│
├── data/                                # 📊 Input data
│   ├── POWER_Point_Hourly_*.csv        # NASA POWER data (2024)
│   └── Techno-Economic Data *.xlsx     # Equipment specs
│
├── output/                              # 📈 Generated results (13 files)
│   ├── *.json                          # Configuration & data
│   ├── *.csv                           # Hourly operation
│   ├── *.txt                           # Reports
│   └── *.png                           # Visualizations (8 plots)
│
├── LSTM_VALIDATION_REPORT.md           # Model validation documentation
└── README.md                            # This file
```

---

## 🎯 Usage Examples

### Default Configuration (Press Enter for all)

```bash
$ python main.py

Welcome to Hydrogen Microgrid Optimization!

☀️ Solar System Configuration
------------------------------------
Number of solar panels [50]: ⏎
Panel area (m²) [2.0]: ⏎
Panel efficiency (0-1) [0.20]: ⏎

... (continues with defaults)
```

**Result:** Uses 50 panels, 1 turbine, 30 kW load, Coimbatore location

### Custom Configuration

```bash
☀️ Solar System Configuration
------------------------------------
Number of solar panels [50]: 100
Panel area (m²) [2.0]: 2.5
Panel efficiency (0-1) [0.20]: 0.22

🌬️ Wind System Configuration
------------------------------------
Number of wind turbines [1]: 2
Turbine diameter (m) [10.0]: 12.0
Rated power per turbine (kW) [50.0]: 60.0

⚡ Load Configuration
------------------------------------
Constant load demand (kW) [30]: 50

⚖️ TOPSIS Weights
------------------------------------
Cost weight [0.4]: 0.5
Emissions weight [0.3]: 0.3
Grid dependence weight [0.3]: 0.2
```

**Result:** Larger system (100 panels, 2 turbines), higher load (50 kW), cost-focused optimization

---

## 📊 System Performance

### LSTM Model (Seq2Seq)

| Metric | Value | Status |
|--------|-------|--------|
| R² Score | 0.8834 | ✅ Excellent (88.34% variance) |
| MAE | 9.51 kW | ✅ Good |
| RMSE | 17.25 kW | ✅ Good |
| Training Time | 18 epochs | ✅ Converged |

### Weather Forecasting Accuracy

| Parameter | R² Score | Rating |
|-----------|----------|--------|
| Solar Irradiance | 0.88 | ⭐⭐⭐⭐⭐ Excellent |
| Temperature | 0.87 | ⭐⭐⭐⭐⭐ Excellent |
| Humidity | 0.82 | ⭐⭐⭐⭐ Very Good |
| Wind Speed | 0.54 | ⭐⭐⭐ Acceptable* |
| Precipitation | 0.76 | ⭐⭐⭐⭐ Very Good |

\*Wind forecasting is weaker due to chaotic fluid dynamics (inherent physical limitation, not model issue)

### Optimization Results

| Aspect | Typical Value |
|--------|---------------|
| Pareto Solutions | 100 configurations |
| Self-Sufficiency | 60-90% |
| Renewable Fraction | 80-95% |
| Grid Import | 50-150 kWh/day |
| System Cost | ₹4-12 lakhs INR |

---

## 🧩 Layer-by-Layer Guide

### Layer 0: User Interface

**Purpose:** Collect configuration interactively

**Collects:**
- Solar: panels, area, efficiency
- Wind: turbines, diameter, rated power
- Location: lat/lon, name
- Load: constant demand (kW)
- TOPSIS weights: cost, emissions, grid

**Smart Features:**
- All inputs have sensible defaults
- Weights auto-normalized to sum=1.0
- Configuration summary with calculated values
- Restart option if unhappy

### Layer 1: Data Loading

**Purpose:** Load NASA POWER meteorological data

**Features:**
- Parses POWER CSV format
- Adds temporal features (hour, day, month, cyclical encoding)
- Extracts recent 168 hours (7 days) for LSTM input
- Total: 13 features per hour

**Weather Parameters:**
- Solar irradiance (W/m²)
- Wind speed (m/s)
- Temperature (°C)
- Humidity (%)
- Precipitation (mm/hr)

### Layer 2: LSTM Forecasting

**Purpose:** 24-hour weather prediction

**Model:** Seq2Seq LSTM (Encoder-Decoder)
- Input: 168 hours × 13 features
- Output: 24 hours × 5 weather parameters

**Performance:** R²=0.8834 (26% better MAE than Base LSTM)

**Why Seq2Seq?**
- Better for multi-step time series
- Encoder captures patterns
- Decoder generates sequence

### Layer 2.5: Power Calculation

**Purpose:** Convert weather → electrical power

**Physics:**
- Solar: `P = Irradiance × Area × Efficiency / 1000`
- Wind: `P = 0.5 × ρ × A × v³ × η / 1000`
  - ρ = 1.225 kg/m³ (air density)
  - A = π(D/2)² (swept area)
  - η = 0.35 (turbine efficiency, ~60% of Betz limit)

**Output:** 24-hour power profile (solar, wind, total)

### Layer 3: NSGA-II Optimization

**Purpose:** Find Pareto-optimal microgrid designs

**Optimization Problem:**
- **Variables (7):** Battery capacity, electrolyzer power, fuel cell power, H₂ tank, 3 technology types
- **Objectives (3):** Minimize cost, emissions, grid dependence
- **Constraints:** Component capacity limits

**Technology Combinations:** 3 × 3 × 2 = 18 configurations
- Electrolyzer: AEL, PEMEC, Other_EL
- Fuel Cell: PEMFC, SOFC, Other_FC
- Battery: Li-ion, Flow battery

**Output:** 100 Pareto-optimal solutions (no solution dominates another)

### Layer 4: TOPSIS Ranking

**Purpose:** Select best solution from Pareto frontier

**Algorithm:** TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution)

**Steps:**
1. Normalize objectives
2. Apply user weights
3. Calculate ideal best/worst
4. Measure separation distances
5. Rank by proximity to ideal

**Criteria Weights (user-defined):**
- Cost: 40%
- Emissions: 30%
- Grid Dependence: 30%

**Output:** Solutions sorted by TOPSIS score (0-1, higher = better)

### Layer 5: Operation Simulation

**Purpose:** Hour-by-hour microgrid operation

**Energy Management:**
- **Surplus:** Charge battery → Produce H₂ → Export
- **Deficit:** Discharge battery → Use H₂ → Import

**Tracks:**
- Battery SOC (State of Charge)
- H₂ tank level
- Grid import/export
- Component utilization

**Output:** 24-hour DataFrame with 16 columns

### Layer 6: Results Visualization

**Purpose:** Comprehensive output generation

**10 Output Files:**
1. `power_profile.png` - Generation vs Load
2. `battery_operation.png` - SOC + Power flows
3. `hydrogen_system.png` - H₂ level + Electrolyzer/FC
4. `grid_interaction.png` - Import/Export
5. `energy_balance.png` - Pie charts
6. `component_utilization.png` - Bar chart
7. `cost_breakdown.png` - Cost distribution
8. `complete_dashboard.png` - All-in-one (20×12")
9. `operation_report.txt` - Detailed metrics
10. `executive_summary.json` - JSON summary

---

## 📈 Output Files Guide

### Must-See Files

**1. `output/complete_dashboard.png`** ← **START HERE!**
- Comprehensive 8-panel visualization
- Shows all key metrics at a glance
- Perfect for presentations

**2. `output/operation_report.txt`**
- Human-readable detailed report
- System configuration
- Energy performance
- Storage performance

**3. `output/executive_summary.json`**
- Programmatic access to all metrics
- Easy to parse for further analysis
- Contains all key numbers

### All Output Files

| File | Type | Contents |
|------|------|----------|
| `user_config.json` | JSON | User configuration |
| `weather_forecast.json` | JSON | 24-hour weather forecast |
| `power_forecast.json` | JSON | Power generation forecast |
| `pareto_solutions.json` | JSON | 100 Pareto solutions |
| `ranked_solutions.json` | JSON | TOPSIS ranked solutions |
| `ranking_summary.txt` | TXT | Top 10 solutions |
| `hourly_operation.csv` | CSV | Hour-by-hour data |
| `power_profile.png` | PNG | Generation & load plot |
| `battery_operation.png` | PNG | Battery SOC & power |
| `hydrogen_system.png` | PNG | H₂ system operation |
| `grid_interaction.png` | PNG | Grid import/export |
| `energy_balance.png` | PNG | Energy pie charts |
| `component_utilization.png` | PNG | Utilization bar chart |
| `cost_breakdown.png` | PNG | Cost distribution |
| `complete_dashboard.png` | PNG | Comprehensive dashboard |
| `operation_report.txt` | TXT | Detailed report |
| `executive_summary.json` | JSON | Summary metrics |

**Total:** 17 files (13 in main flow + 4 intermediate)

---

## 🔧 Configuration Tips

### Cost-Focused Configuration

```
Cost weight: 0.6
Emissions weight: 0.2
Grid dependence weight: 0.2
```

**Result:** Cheapest system, may import more from grid

### Eco-Focused Configuration

```
Cost weight: 0.2
Emissions weight: 0.6
Grid dependence weight: 0.2
```

**Result:** Lowest emissions, may cost more

### Off-Grid Focused Configuration

```
Cost weight: 0.2
Emissions weight: 0.2
Grid dependence weight: 0.6
```

**Result:** Maximum self-sufficiency, larger battery/H₂ storage

### Balanced Configuration (Default)

```
Cost weight: 0.4
Emissions weight: 0.3
Grid dependence weight: 0.3
```

**Result:** Compromise between all three criteria

---

## 🧪 Testing

Each module can be tested independently:

```bash
# Test user interface
python src/user_interface.py

# Test data loader
python src/data_loader.py

# Test LSTM forecaster
python src/lstm_forecaster.py

# Test power calculator
python src/power_calculator.py

# Test optimizer
python src/nsga2_optimizer.py

# Test TOPSIS ranker
python src/topsis_ranker.py

# Test simulator
python src/operation_simulator.py

# Test visualizer
python src/results_visualizer.py
```

Each module includes a test harness in its `if __name__ == "__main__"` block.

---

## 🐛 Troubleshooting

### "Model file not found"

**Solution:** Ensure `model/weather_lstm_model.pth` exists. Train using `seq2seq_lstm.ipynb`.

### "Data file not found"

**Solution:** Ensure `data/POWER_Point_Hourly_*.csv` exists. Download from NASA POWER.

### "Import error: layer3_nsga2_optimization"

**Solution:** This is expected if old layer files are missing. System will use dummy solutions for testing.

### Slow optimization

**Solution:** Reduce generations or population size:
```python
optimizer.optimize(n_generations=25, population_size=50)
```

---

## 📚 Documentation

- **LSTM_VALIDATION_REPORT.md**: Complete model validation
- **This README**: System architecture & usage
- **Inline docstrings**: Every function documented
- **output/operation_report.txt**: Per-run detailed report

---

## 🔮 Future Enhancements

- [ ] Web interface (Flask/Streamlit)
- [ ] Multi-day simulation (7/30 days)
- [ ] Economic analysis (NPV, IRR, LCOE)
- [ ] Real-time operation with live weather
- [ ] Ensemble models (LSTM + Transformer)

---

## 📜 License

Academic research project. For educational use only.

---

## 🙏 Acknowledgments

- **NASA POWER Project**: Free meteorological data
- **PyMOO**: Multi-objective optimization framework
- **PyTorch**: Deep learning framework
- **Matplotlib**: Visualization library

---

## 📞 Contact

For questions or collaboration:
- 🎓 Project: S5 Data-Driven Decision Making
- 📅 Date: January 2025

---

## 🎉 Quick Summary

**What it does:** Uses machine learning to forecast weather, evolutionary algorithms to optimize microgrid design, and multi-criteria decision making to select the best configuration.

**How to use:** `python main.py` → Answer prompts (or press Enter for defaults) → Get 13 output files

**Key output:** `output/complete_dashboard.png` (all-in-one visualization)

**Execution time:** ~2-5 minutes

**Enjoy! 🚀**
