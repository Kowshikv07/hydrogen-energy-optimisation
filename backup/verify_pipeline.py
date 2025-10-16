"""
Quick verification script to check if all components are ready for pipeline execution
"""

import sys
from pathlib import Path

def check_component(name, paths, required=True):
    """Check if component files exist"""
    print(f"\n{'='*60}")
    print(f"🔍 Checking: {name}")
    print(f"{'='*60}")
    
    all_exist = True
    for path_str in paths:
        path = Path(path_str)
        exists = path.exists()
        status = "✅" if exists else ("❌" if required else "⚠️")
        req_text = " (REQUIRED)" if required and not exists else ""
        
        print(f"{status} {path}{req_text}")
        
        if required and not exists:
            all_exist = False
    
    return all_exist

def main():
    print("="*60)
    print("🚀 PIPELINE READINESS CHECK")
    print("="*60)
    
    all_ready = True
    
    # Layer 1: Data
    all_ready &= check_component(
        "Layer 1: Data Preprocessing",
        [
            "data/POWER_Point_Hourly_20240101_20241231_011d07N_076d94E_LST.csv",
            "data/system_config.json",
            "data/preprocessed_power_data.csv"
        ],
        required=True
    )
    
    # Layer 2: LSTM Model
    all_ready &= check_component(
        "Layer 2: LSTM Model Files",
        [
            "model/lstm copy.ipynb",
            "model/weather_lstm_model.pth",
            "model/weather_scaler_X.pkl",
            "model/weather_scaler_y.pkl",
            "model/weather_lstm_config.json"
        ],
        required=True
    )
    
    # Additional LSTM architectures (optional)
    check_component(
        "Layer 2: Alternative LSTM Architectures (Optional)",
        [
            "model/seq2seq_lstm.ipynb",
            "model/stacked_lstm.ipynb",
            "model/test_saved_model.py"
        ],
        required=False
    )
    
    # Layer 3: NSGA-II
    all_ready &= check_component(
        "Layer 3: NSGA-II Optimization",
        [
            "layer3_nsga2_optimization.py"
        ],
        required=True
    )
    
    # Pipeline execution
    all_ready &= check_component(
        "Complete Pipeline",
        [
            "run_complete_pipeline.py",
            "README.md"
        ],
        required=True
    )
    
    # Output directory
    output_dir = Path("output")
    if not output_dir.exists():
        print(f"\n📁 Creating output directory...")
        output_dir.mkdir(exist_ok=True)
        print(f"   ✅ output/ directory created")
    
    # Final verdict
    print("\n" + "="*60)
    if all_ready:
        print("✅ ALL REQUIRED COMPONENTS READY!")
        print("="*60)
        print("\n🚀 You can now run the complete pipeline:")
        print("   python run_complete_pipeline.py")
        print("\n📝 Or read the documentation:")
        print("   README.md")
    else:
        print("❌ MISSING REQUIRED COMPONENTS!")
        print("="*60)
        print("\n⚠️ Action Required:")
        print("   1. Train LSTM model: Open model/lstm copy.ipynb and run all cells")
        print("   2. Verify data files: Check data/ directory for CSV files")
        print("   3. Re-run this check: python verify_pipeline.py")
    
    print("="*60)
    
    # Python dependencies
    print("\n🐍 Checking Python Dependencies:")
    print("="*60)
    
    deps = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'Scikit-learn',
        'pymoo': 'pymoo (NSGA-II)',
        'pickle': 'Pickle',
        'json': 'JSON'
    }
    
    missing_deps = []
    for module, name in deps.items():
        try:
            __import__(module)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} - NOT INSTALLED")
            missing_deps.append(name)
    
    if missing_deps:
        print(f"\n⚠️ Install missing dependencies:")
        print(f"   pip install torch numpy pandas scikit-learn pymoo")
    
    print("="*60)
    
    return all_ready

if __name__ == "__main__":
    ready = main()
    sys.exit(0 if ready else 1)
