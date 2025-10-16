"""
User Interface Module
====================
Handles all user input collection and welcome messages.
"""

import json
from typing import Dict


def display_welcome():
    """Display welcome banner and system description."""
    print("""
    ╔════════════════════════════════════════════════════════════════════════════╗
    ║                                                                            ║
    ║    🔋 HYDROGEN MICROGRID OPTIMIZATION SYSTEM 🔋                           ║
    ║                                                                            ║
    ║    A 5-Layer Intelligent Decision Support System for                      ║
    ║    Renewable Energy + Hydrogen Storage Microgrid Design                   ║
    ║                                                                            ║
    ║    Layers:                                                                 ║
    ║      1️⃣  Data Preprocessing (NASA POWER Meteorological Data)              ║
    ║      2️⃣  LSTM Weather Forecasting (PyTorch Deep Learning)                 ║
    ║      3️⃣  NSGA-II Multi-Objective Optimization                             ║
    ║      4️⃣  TOPSIS Multi-Criteria Decision Making                            ║
    ║      5️⃣  Detailed Operation Analysis & Visualization                      ║
    ║                                                                            ║
    ╚════════════════════════════════════════════════════════════════════════════╝
    """)


def get_user_inputs() -> Dict:
    """
    Collect user inputs for microgrid configuration.
    
    Returns:
        Dict containing all user configuration parameters
    """
    print("\n📝 Please provide your microgrid configuration:\n")
    
    config = {}
    
    # ========== RENEWABLE ENERGY SYSTEM ==========
    print("🔆 SOLAR POWER SYSTEM")
    print("-" * 50)
    
    config['n_solar_panels'] = int(input("Number of solar panels [default: 50]: ") or "50")
    config['solar_panel_area_m2'] = float(input("Area per panel (m²) [default: 20]: ") or "20")
    config['solar_efficiency'] = float(input("Solar panel efficiency (0-1) [default: 0.20]: ") or "0.20")
    
    print("\n🌬️  WIND POWER SYSTEM")
    print("-" * 50)
    
    config['n_wind_turbines'] = int(input("Number of wind turbines [default: 1]: ") or "1")
    config['wind_turbine_diameter_m'] = float(input("Rotor diameter (m) [default: 10]: ") or "10")
    config['wind_efficiency'] = float(input("Wind turbine efficiency (0-1) [default: 0.35]: ") or "0.35")
    config['wind_rated_power_kw'] = float(input("Rated power per turbine (kW) [default: 50]: ") or "50")
    
    # ========== LOCATION (FIXED) ==========
    print("\n📍 LOCATION (Fixed)")
    print("-" * 50)
    
    # Fixed location: Karnataka, India (where the data is from)
    config['latitude'] = 11.07  # Fixed
    config['longitude'] = 76.94  # Fixed
    config['altitude_m'] = 800.0  # Fixed
    config['location_name'] = "Karnataka, India"
    
    print(f"   Location: {config['location_name']}")
    print(f"   Coordinates: {config['latitude']}°N, {config['longitude']}°E")
    print(f"   Altitude: {config['altitude_m']} m")
    print("   ℹ️  Location is fixed to match the weather data")
    
    # ========== LOAD PROFILE ==========
    print("\n⚡ LOAD DEMAND")
    print("-" * 50)
    
    config['avg_load_kw'] = float(input("Average load (kW) [default: 100]: ") or "100")
    config['peak_load_kw'] = float(input("Peak load (kW) [default: 150]: ") or "150")
    config['load_profile_type'] = input("Load profile type (residential/commercial/industrial) [default: residential]: ") or "residential"
    
    # ========== OPTIMIZATION PREFERENCES ==========
    print("\n🎯 OPTIMIZATION PREFERENCES")
    print("-" * 50)
    
    config['priority'] = input("Priority (cost/environment/reliability/balanced) [default: balanced]: ").lower() or "balanced"
    config['max_grid_import_kwh'] = float(input("Maximum grid import per day (kWh) [default: 50]: ") or "50")
    config['min_self_sufficiency_pct'] = float(input("Minimum self-sufficiency (%) [default: 70]: ") or "70")
    
    # ========== DISPLAY SUMMARY ==========
    print("\n" + "="*60)
    print("CONFIGURATION SUMMARY")
    print("="*60)
    print(f"\n🔆 Solar: {config['n_solar_panels']} panels × {config['solar_panel_area_m2']} m² "
          f"(η={config['solar_efficiency']:.0%})")
    print(f"   Total area: {config['n_solar_panels'] * config['solar_panel_area_m2']:.0f} m²")
    
    print(f"\n🌬️  Wind: {config['n_wind_turbines']} turbine(s) × {config['wind_rated_power_kw']} kW "
          f"(D={config['wind_turbine_diameter_m']}m, η={config['wind_efficiency']:.0%})")
    
    print(f"\n📍 Location: {config['location_name']}")
    print(f"   Coordinates: {config['latitude']}°N, {config['longitude']}°E")
    print(f"   Altitude: {config['altitude_m']} m")
    
    print(f"\n⚡ Load Profile: {config['load_profile_type'].title()}")
    print(f"   Average: {config['avg_load_kw']} kW")
    print(f"   Peak: {config['peak_load_kw']} kW")
    print(f"   Daily energy: {config['avg_load_kw'] * 24:.0f} kWh")
    
    print(f"\n🎯 Optimization:")
    print(f"   Priority: {config['priority'].title()}")
    print(f"   Max grid import: {config['max_grid_import_kwh']} kWh/day")
    print(f"   Min self-sufficiency: {config['min_self_sufficiency_pct']}%")
    
    print("="*60)
    
    # Confirm
    confirm = input("\n✓ Proceed with this configuration? (yes/no) [default: yes]: ").lower() or "yes"
    
    if confirm not in ['yes', 'y']:
        print("\n🔄 Restarting configuration...")
        return get_user_inputs()
    
    return config


if __name__ == "__main__":
    # Test the interface
    display_welcome()
    config = get_user_inputs()
    print("\n✅ Configuration complete!")
    print(json.dumps(config, indent=2))
