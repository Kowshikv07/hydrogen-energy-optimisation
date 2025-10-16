# 🚀 Hydrogen Microgrid Optimization - Complete 4-Layer Architecture

## 📊 Project Overview

Advanced data-driven optimization system for hydrogen-based renewable microgrids using LSTM forecasting and multi-objective optimization.

**Technology Stack**: PyTorch 2.8.0 | NSGA-II | TOPSIS | Python 3.x

**Optimization Space**: 18 Technology Combinations (3 Electrolyzers × 3 Fuel Cells × 2 Batteries)

---

## 🏗️ System Architecture

### Layer 1: Data Preprocessing ✅
- **Input**: NASA POWER meteorological data (365 days, hourly)
- **Features**: 12 input features (weather + temporal encoding)
- **Output**: Scaled sequences for LSTM training
- **File**: `data/preprocessed_power_data.csv`

### Layer 2: LSTM Weather Forecasting ⚡
- **Approach**: Weather-first prediction → Physics-based power conversion
- **Input**: 168 hours (7 days) historical data
- **Output**: 24-hour forecast of 5 meteorological parameters
- **Power Conversion**:
  - Solar: `P = Irradiance × 0.20 × 1000 / 1000` (kW)
  - Wind: `P = 0.5 × 1.225 × 78.5 × v³ × 0.35 / 1000` (kW, capped 50kW)

**3 LSTM Architectures**:

| Model | Layers | Parameters | Architecture | Use Case |
|-------|--------|------------|--------------|----------|
| **Base LSTM** | 2 | 134,328 | 128→64 units | Production baseline |
| **Seq2Seq LSTM** | 2+2 | ~200K | Encoder-Decoder | Improved sequences |
| **Stacked LSTM** | 4 | ~600K | 256→128→64→32 | Complex patterns |

### Layer 3: NSGA-II Optimization 🧬
- **Algorithm**: Multi-objective genetic algorithm (NSGA-II)
- **Decision Variables**: 7 parameters
  1. Battery Capacity (kWh): 0-200
  2. Electrolyzer Power (kW): 0-100
  3. Fuel Cell Power (kW): 0-100
  4. H2 Tank Capacity (kg): 0-100
  5. Electrolyzer Type: 0-2 (AEL, PEMEC, Other_EL)
  6. Fuel Cell Type: 0-2 (PEMFC, SOFC, Other_FC)
  7. Battery Type: 0-1 (Li-ion, Flow Battery)

- **Objectives** (Minimize all):
  1. Total Cost (€) - CAPEX + OPEX over 20 years
  2. CO2 Emissions (kg) - From grid imports
  3. Grid Dependence (kWh) - Net energy from grid

- **Output**: Pareto-optimal frontier (100 solutions)

### Layer 4: TOPSIS Decision Making 🎯
- **Method**: Multi-criteria decision analysis
- **Weights**: Cost (40%), Emissions (30%), Grid (30%)
- **Process**:
  1. Normalize objectives
  2. Calculate weighted normalized matrix
  3. Compute ideal/negative-ideal distances
  4. Rank solutions by TOPSIS score
- **Output**: Single best-recommended solution

---

## 📁 Project Structure

```
prj_final/
│
├── data/
│   ├── POWER_Point_Hourly_20240101_20241231_011d07N_076d94E_LST.csv  # Raw NASA data
│   ├── Techno-Economic Data for Hydrogen Storage-Based Microgrids.xlsx  # Equipment specs
│   ├── system_config.json                    # 18 technology configurations
│   └── preprocessed_power_data.csv           # Processed training data
│
├── model/
│   ├── lstm copy.ipynb                       # ⭐ Base LSTM (weather-first)
│   ├── seq2seq_lstm.ipynb                    # Encoder-Decoder LSTM
│   ├── stacked_lstm.ipynb                    # Deep 4-layer LSTM
│   ├── test_saved_model.py                   # Model validation script
│   ├── weather_lstm_model.pth                # Trained model weights
│   ├── weather_scaler_X.pkl                  # Input scaler
│   ├── weather_scaler_y.pkl                  # Output scaler
│   └── weather_lstm_config.json              # Model configuration
│
├── layer3_nsga2_optimization.py              # NSGA-II optimizer (7 variables)
├── run_complete_pipeline.py                  # ⭐ Full pipeline execution
│
└── output/
    ├── layer3_nsga2_results.json             # Pareto solutions
    └── layer4_topsis_results.json            # Ranked solutions
```

---

## 🚀 Quick Start

### 1. Train LSTM Model (One-time)

**Option A: Use Jupyter Notebook** (Recommended)
```bash
jupyter notebook
# Open model/lstm copy.ipynb
# Run all cells
```

**Option B: Python Script**
```bash
python model/lstm.py  # If script version exists
```

**Training Output**:
- `weather_lstm_model.pth` - Model weights
- `weather_scaler_X.pkl` - Input scaler
- `weather_scaler_y.pkl` - Output scaler
- `weather_lstm_config.json` - Configuration

### 2. Test Trained Model (Optional)

```bash
python model/test_saved_model.py
```

**Expected Output**:
```
✅ Model loaded: 134,328 parameters
✅ 24-hour forecast generated
📊 Average total power: 53.56 kW
☀️ Average solar power: 52.48 kW
💨 Average wind power: 1.08 kW
```

### 3. Run Complete Pipeline

```bash
python run_complete_pipeline.py
```

**Pipeline Execution**:
1. ✅ Load LSTM model and scalers
2. ⚡ Generate 24-hour power forecast
3. 🧬 Run NSGA-II optimization (50 generations)
4. 🎯 Perform TOPSIS ranking
5. 💾 Save results to `output/` directory

**Expected Runtime**: 5-15 minutes (depends on hardware)

---

## 📊 Understanding the Results

### NSGA-II Results (`output/layer3_nsga2_results.json`)

```json
{
  "optimization_info": {
    "algorithm": "NSGA-II",
    "n_generations": 50,
    "population_size": 100,
    "n_objectives": 3,
    "n_pareto_solutions": 87
  },
  "solutions": [
    {
      "decision_variables": {
        "battery_capacity_kwh": 125.3,
        "electrolyzer_power_kw": 45.2,
        "fuel_cell_power_kw": 38.7,
        "h2_tank_capacity_kg": 15.8,
        "electrolyzer_type": "PEMEC",
        "fuel_cell_type": "PEMFC",
        "battery_type": "LI_BATTERY"
      },
      "objectives": {
        "total_cost_eur": 185234.5,
        "co2_emissions_kg": 1234.7,
        "grid_dependence_kwh": 456.2
      }
    },
    ...
  ]
}
```

### TOPSIS Results (`output/layer4_topsis_results.json`)

```json
{
  "weights": {
    "cost": 0.4,
    "emissions": 0.3,
    "grid": 0.3
  },
  "ranked_solutions": [
    {
      "rank": 1,
      "topsis_score": 0.8756,
      "decision_variables": {...},
      "objectives": {...}
    },
    ...
  ]
}
```

**Key Metrics**:
- **TOPSIS Score**: 0-1 (higher = better overall performance)
- **Rank**: 1 = best solution based on weighted criteria
- **Total Cost**: CAPEX + 20-year OPEX (in EUR, convert ×85 for INR)
- **CO2 Emissions**: Annual emissions from grid dependency
- **Grid Dependence**: Net energy imported from grid

---

## 🔬 LSTM Model Details

### Weather-First Approach

**Why Not Direct Power Prediction?**
- ❌ Black-box approach, no interpretability
- ❌ Cannot leverage physical laws
- ❌ Requires large training data

**Weather-First Advantages**:
- ✅ Physics-based power conversion
- ✅ Interpretable forecasts
- ✅ Respects causality (weather → power)
- ✅ Domain knowledge integration

### Input Features (12)
```python
weather_features = [
    'ALLSKY_SFC_SW_DWN',    # Solar irradiance (W/m²)
    'WS10M',                 # Wind speed at 10m (m/s)
    'WS50M',                 # Wind speed at 50m (m/s)
    'ALLSKY_SFC_SW_DNI',    # Direct normal irradiance
    'ALLSKY_SFC_SW_DIFF'    # Diffuse irradiance
]

temporal_features = [
    'hour_sin', 'hour_cos',   # Hour encoding
    'day_sin', 'day_cos',     # Day-of-year encoding
    'week_sin', 'week_cos',   # Week encoding
    'month'                    # Month (1-12)
]
```

### Output Forecast (24 hours × 5 parameters)
- 24-hour ahead weather forecast
- Converted to power via physics formulas
- Updated hourly for real-time operation

### Model Performance (Base LSTM)
- **Training**: 18 epochs (early stage)
- **Architecture**: 2 LSTM layers (128→64)
- **Validation**: RMSE ~15 kW (needs more training)
- **Inference Time**: <100ms per forecast

---

## 🛠️ Technology Configurations (18 Total)

### Electrolyzers (3 Types)
| Type | Efficiency | CAPEX (€/kW) | OPEX (€/kW/year) |
|------|-----------|--------------|------------------|
| **AEL** | 67% | 800 | 40 |
| **PEMEC** | 70% | 1100 | 55 |
| **Other_EL** | 65% | 900 | 45 |

### Fuel Cells (3 Types)
| Type | Efficiency | CAPEX (€/kW) | OPEX (€/kW/year) |
|------|-----------|--------------|------------------|
| **PEMFC** | 55% | 1500 | 75 |
| **SOFC** | 60% | 2000 | 100 |
| **Other_FC** | 50% | 1200 | 60 |

### Batteries (2 Types)
| Type | Round-Trip Eff. | CAPEX (€/kWh) | Cycle Life |
|------|----------------|---------------|------------|
| **Li-ion** | 95% | 300 | 5000 |
| **Flow Battery** | 80% | 500 | 10000 |

**Total Combinations**: 3 × 3 × 2 = **18 configurations**

---

## 📈 Next Steps & Enhancements

### Immediate Tasks
- [ ] **Train all 3 LSTM models** (100 epochs with early stopping)
- [ ] **Compare architectures** (Base vs Seq2Seq vs Stacked)
- [ ] **Select best model** for production deployment
- [ ] **Run full pipeline** with trained model

### Layer 5: Visualization (Future Work)
- [ ] Pareto frontier plot (interactive Plotly)
- [ ] Technology distribution histogram
- [ ] Sensitivity analysis (weight variations)
- [ ] Cost breakdown charts
- [ ] 24-hour operation timeline
- [ ] Comparative dashboard (18 configurations)

### Model Improvements
- [ ] Hyperparameter tuning (grid search)
- [ ] Ensemble methods (combine 3 LSTMs)
- [ ] Attention mechanisms
- [ ] Transfer learning from other locations
- [ ] Uncertainty quantification

### Optimization Enhancements
- [ ] Dynamic weights (user-adjustable)
- [ ] Constraint handling (reliability, space)
- [ ] Multi-year simulation
- [ ] Degradation modeling
- [ ] Real-time re-optimization

---

## 🐛 Troubleshooting

### LSTM Model Not Found
```bash
FileNotFoundError: weather_lstm_model.pth not found
```
**Solution**: Train the model first using `model/lstm copy.ipynb`

### CUDA Out of Memory
```bash
RuntimeError: CUDA out of memory
```
**Solution**: Model automatically falls back to CPU. For GPU training, reduce batch size in notebook.

### NSGA-II Slow Convergence
**Solution**: 
- Increase population size (100 → 200)
- More generations (50 → 100)
- Check forecast quality (garbage in = garbage out)

### Low TOPSIS Scores (<0.5)
**Cause**: All solutions are similar (lack of diversity)
**Solution**:
- Adjust NSGA-II crossover/mutation rates
- Wider decision variable bounds
- Different initial population

---

## 📚 References

### Algorithms
- **NSGA-II**: Deb et al. (2002) - "A fast and elitist multiobjective genetic algorithm"
- **TOPSIS**: Hwang & Yoon (1981) - "Multiple Attribute Decision Making"
- **LSTM**: Hochreiter & Schmidhuber (1997) - "Long Short-Term Memory"

### Data Sources
- **NASA POWER**: https://power.larc.nasa.gov/
- **Techno-Economic Data**: Research paper dataset (provided)

### Dependencies
```bash
pip install torch numpy pandas pymoo scikit-learn openpyxl
```

---

## 👥 Contributing

### Code Style
- PEP 8 compliance
- Docstrings for all functions
- Type hints where applicable

### Testing
```bash
# Test LSTM
python model/test_saved_model.py

# Test NSGA-II only
python layer3_nsga2_optimization.py --test

# Full pipeline
python run_complete_pipeline.py
```

---

## 📝 License

Academic project - Free to use for research and education.

---

## 🎯 Key Takeaways

1. **Weather-First LSTM** beats direct power prediction (physics-based)
2. **18 Technology Combinations** provide diverse design space
3. **NSGA-II** finds trade-offs (cost vs emissions vs grid)
4. **TOPSIS** selects single best solution from Pareto front
5. **4-Layer Architecture** is modular and extensible

**Result**: Data-driven, physics-informed, multi-objective optimization for renewable hydrogen microgrids! 🚀

---

*Last Updated*: 2025
*Status*: ✅ Layer 1-4 Complete | 🔄 Layer 5 (Visualization) Pending
