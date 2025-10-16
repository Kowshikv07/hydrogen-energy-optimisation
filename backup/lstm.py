"""
Base LSTM Model for Power Generation Forecasting
================================================

This script implements a baseline LSTM model for 24-hour ahead power generation
forecasting in a hydrogen microgrid system using PyTorch.

Author: Hydrogen Microgrid Project
Date: October 2025
Framework: PyTorch 2.8.0
"""

# Standard libraries
import os
import json
import pickle
from datetime import datetime
import argparse

# Data manipulation
import numpy as np
import pandas as pd

# Deep learning - PyTorch
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torch.optim as optim

# Preprocessing and metrics
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Utilities
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class BaseLSTM(nn.Module):
    """
    Base LSTM model for power generation forecasting
    
    Architecture:
    - 2-layer LSTM with dropout
    - Dense layers for multi-step output
    - Linear output layer for 24-hour forecast
    
    Args:
        input_size (int): Number of input features
        hidden_sizes (list): List of LSTM hidden layer sizes [layer1, layer2]
        output_size (int): Forecast horizon (24 hours)
        dropout_rate (float): Dropout probability for regularization
    """
    
    def __init__(self, input_size, hidden_sizes=[128, 64], output_size=24, dropout_rate=0.2):
        super(BaseLSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.dropout_rate = dropout_rate
        
        # First LSTM layer
        self.lstm1 = nn.LSTM(input_size, hidden_sizes[0], batch_first=True)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # Second LSTM layer
        self.lstm2 = nn.LSTM(hidden_sizes[0], hidden_sizes[1], batch_first=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Dense layers
        self.fc1 = nn.Linear(hidden_sizes[1], 64)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout_rate)
        
        # Output layer
        self.fc_out = nn.Linear(64, output_size)
    
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, features)
        
        Returns:
            torch.Tensor: Output predictions of shape (batch, output_size)
        """
        # First LSTM layer
        lstm1_out, _ = self.lstm1(x)
        lstm1_out = self.dropout1(lstm1_out)
        
        # Second LSTM layer
        lstm2_out, _ = self.lstm2(lstm1_out)
        lstm2_out = self.dropout2(lstm2_out)
        
        # Take only the last time step output
        last_output = lstm2_out[:, -1, :]
        
        # Dense layers
        x = self.fc1(last_output)
        x = self.relu(x)
        x = self.dropout3(x)
        
        # Output
        output = self.fc_out(x)
        
        return output


def load_and_preprocess_data(data_path, seq_length=168, forecast_horizon=24):
    """
    Load and preprocess meteorological data for LSTM training
    
    Args:
        data_path (str): Path to preprocessed CSV file
        seq_length (int): Input sequence length (hours)
        forecast_horizon (int): Output forecast length (hours)
    
    Returns:
        tuple: (X_train, y_train, X_val, y_val, X_test, y_test, scaler_X, scaler_y, feature_cols)
    """
    print("📂 Loading data...")
    df = pd.read_csv(data_path)
    
    # Convert datetime column
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)
    
    print(f"   ✅ Data loaded: {df.shape}")
    print(f"   Date range: {df.index.min()} to {df.index.max()}")
    
    # Feature engineering: Calculate power generation
    print("\n⚙️ Engineering features...")
    
    # Solar power estimation
    solar_efficiency = 0.20
    panel_area = 1000
    df['solar_power_kw'] = df['ALLSKY_SFC_SW_DWN'] * solar_efficiency * panel_area / 1000
    
    # Wind power estimation
    if 'WS10M' in df.columns:
        air_density = 1.225
        turbine_area = 78.5
        wind_efficiency = 0.35
        df['wind_power_kw'] = 0.5 * air_density * turbine_area * (df['WS10M'] ** 3) * wind_efficiency / 1000
        df['wind_power_kw'] = df['wind_power_kw'].clip(0, 50)
        df['total_generation_kw'] = df['solar_power_kw'] + df['wind_power_kw']
    else:
        df['total_generation_kw'] = df['solar_power_kw']
    
    print(f"   Solar power: {df['solar_power_kw'].min():.2f} - {df['solar_power_kw'].max():.2f} kW")
    if 'wind_power_kw' in df.columns:
        print(f"   Wind power: {df['wind_power_kw'].min():.2f} - {df['wind_power_kw'].max():.2f} kW")
    print(f"   Total generation: {df['total_generation_kw'].min():.2f} - {df['total_generation_kw'].max():.2f} kW")
    
    # Select features
    feature_cols = [
        'ALLSKY_SFC_SW_DWN',  # Solar irradiance
        'WS10M',               # Wind speed
        'WS50M',               # Wind speed at 50m
        'ALLSKY_SFC_SW_DNI',   # Direct normal irradiance
        'ALLSKY_SFC_SW_DIFF',  # Diffuse irradiance
        'hour_sin', 'hour_cos', # Temporal features
        'day_sin', 'day_cos',
        'day_of_week',
        'is_weekend',
        'is_daytime',
    ]
    
    # Filter available features
    feature_cols = [col for col in feature_cols if col in df.columns]
    print(f"   ✅ Selected {len(feature_cols)} features")
    
    # Create sequences
    print(f"\n🔄 Creating sequences...")
    print(f"   Input window: {seq_length} hours")
    print(f"   Output window: {forecast_horizon} hours")
    
    features = df[feature_cols]
    target = df['total_generation_kw']
    
    X, y = create_sequences(features, target, seq_length, forecast_horizon)
    print(f"   ✅ Created {len(X)} sequences")
    
    # Split data (70% train, 15% val, 15% test)
    train_size = int(0.70 * len(X))
    val_size = int(0.15 * len(X))
    
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    X_test = X[train_size+val_size:]
    y_test = y[train_size+val_size:]
    
    print(f"\n📊 Data split:")
    print(f"   Train: {X_train.shape[0]} samples (70%)")
    print(f"   Validation: {X_val.shape[0]} samples (15%)")
    print(f"   Test: {X_test.shape[0]} samples (15%)")
    
    # Normalize data
    print("\n🔧 Normalizing data...")
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    n_samples_train, n_timesteps, n_features = X_train.shape
    
    # Scale features
    X_train_reshaped = X_train.reshape(-1, n_features)
    X_train_scaled = scaler_X.fit_transform(X_train_reshaped).reshape(n_samples_train, n_timesteps, n_features)
    
    X_val_reshaped = X_val.reshape(-1, n_features)
    X_val_scaled = scaler_X.transform(X_val_reshaped).reshape(X_val.shape[0], n_timesteps, n_features)
    
    X_test_reshaped = X_test.reshape(-1, n_features)
    X_test_scaled = scaler_X.transform(X_test_reshaped).reshape(X_test.shape[0], n_timesteps, n_features)
    
    # Scale targets
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled = scaler_y.transform(y_val)
    y_test_scaled = scaler_y.transform(y_test)
    
    print(f"   ✅ Data normalized")
    
    return (X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, 
            X_test_scaled, y_test_scaled, scaler_X, scaler_y, feature_cols)


def create_sequences(data, target, seq_length=168, forecast_horizon=24):
    """
    Create sequences for LSTM training
    
    Args:
        data (pd.DataFrame): Feature dataframe
        target (pd.Series): Target series
        seq_length (int): Input sequence length
        forecast_horizon (int): Output forecast length
    
    Returns:
        tuple: (X, y) numpy arrays
    """
    X, y = [], []
    
    for i in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data.iloc[i:i+seq_length].values)
        y.append(target.iloc[i+seq_length:i+seq_length+forecast_horizon].values)
    
    return np.array(X), np.array(y)


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train model for one epoch"""
    model.train()
    total_loss = 0
    total_mae = 0
    
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_mae += torch.mean(torch.abs(outputs - batch_y)).item()
    
    avg_loss = total_loss / len(train_loader)
    avg_mae = total_mae / len(train_loader)
    return avg_loss, avg_mae


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    total_mae = 0
    
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            total_loss += loss.item()
            total_mae += torch.mean(torch.abs(outputs - batch_y)).item()
    
    avg_loss = total_loss / len(val_loader)
    avg_mae = total_mae / len(val_loader)
    return avg_loss, avg_mae


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, 
                epochs=100, patience=15, save_path='base_lstm_best.pth'):
    """
    Train the LSTM model with early stopping
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        epochs (int): Maximum epochs
        patience (int): Early stopping patience
        save_path (str): Path to save best model
    
    Returns:
        dict: Training history
    """
    print("\n🚀 Starting training...")
    print("="*60)
    
    history = {
        'loss': [], 'val_loss': [],
        'mae': [], 'val_mae': []
    }
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        # Train
        train_loss, train_mae = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_mae = validate(model, val_loader, criterion, device)
        
        # Store history
        history['loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['mae'].append(train_mae)
        history['val_mae'].append(val_mae)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Print progress
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - "
                  f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                  f"Train MAE: {train_mae:.4f}, Val MAE: {val_mae:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⚠️ Early stopping triggered at epoch {epoch+1}")
                break
    
    # Load best model
    model.load_state_dict(torch.load(save_path))
    
    print("="*60)
    print("✅ Training complete!")
    print(f"   Best train loss: {min(history['loss']):.4f}")
    print(f"   Best validation loss: {min(history['val_loss']):.4f}")
    print(f"   Epochs trained: {len(history['loss'])}")
    
    return history


def evaluate_model(model, test_loader, scaler_y, device):
    """
    Evaluate model on test set
    
    Args:
        model: Trained PyTorch model
        test_loader: Test data loader
        scaler_y: Target scaler for inverse transform
        device: torch device
    
    Returns:
        tuple: (predictions, actuals, metrics)
    """
    print("\n📊 Evaluating on test set...")
    
    model.eval()
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            predictions.append(outputs.cpu().numpy())
            actuals.append(batch_y.numpy())
    
    y_pred_scaled = np.vstack(predictions)
    y_test_scaled = np.vstack(actuals)
    
    # Inverse transform
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_test = scaler_y.inverse_transform(y_test_scaled)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'r2_score': r2
    }
    
    print("="*60)
    print(f"   RMSE: {rmse:.4f} kW")
    print(f"   MAE:  {mae:.4f} kW")
    print(f"   MAPE: {mape:.4f}%")
    print(f"   R²:   {r2:.4f}")
    print("="*60)
    
    return y_pred, y_test, metrics


def plot_training_history(history, save_path='../output/base_lstm_training_history.png'):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('MSE Loss', fontsize=12)
    axes[0].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # MAE
    axes[1].plot(history['mae'], label='Train MAE', linewidth=2)
    axes[1].plot(history['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Training curves saved to '{save_path}'")


def save_model_artifacts(model, scaler_X, scaler_y, config, save_dir='../model'):
    """Save model, scalers, and configuration"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_size': model.input_size,
            'hidden_sizes': model.hidden_sizes,
            'output_size': model.output_size,
            'dropout_rate': model.dropout_rate
        }
    }, os.path.join(save_dir, 'base_lstm_model.pth'))
    print(f"✅ Model saved to '{save_dir}/base_lstm_model.pth'")
    
    # Save scalers
    with open(os.path.join(save_dir, 'scaler_X.pkl'), 'wb') as f:
        pickle.dump(scaler_X, f)
    print(f"✅ Feature scaler saved to '{save_dir}/scaler_X.pkl'")
    
    with open(os.path.join(save_dir, 'scaler_y.pkl'), 'wb') as f:
        pickle.dump(scaler_y, f)
    print(f"✅ Target scaler saved to '{save_dir}/scaler_y.pkl'")
    
    # Save configuration
    with open(os.path.join(save_dir, 'base_lstm_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✅ Configuration saved to '{save_dir}/base_lstm_config.json'")


def main(args):
    """Main training pipeline"""
    print("="*60)
    print("🧠 BASE LSTM MODEL FOR POWER GENERATION FORECASTING")
    print("="*60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")
    print("="*60)
    
    # Load and preprocess data
    (X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, 
     X_test_scaled, y_test_scaled, scaler_X, scaler_y, feature_cols) = load_and_preprocess_data(
        args.data_path, args.seq_length, args.forecast_horizon
    )
    
    # Create data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_scaled),
        torch.FloatTensor(y_train_scaled)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val_scaled),
        torch.FloatTensor(y_val_scaled)
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test_scaled),
        torch.FloatTensor(y_test_scaled)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"\n📊 Data loaders created:")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")
    
    # Build model
    print(f"\n🏗️ Building model...")
    input_size = len(feature_cols)
    output_size = args.forecast_horizon
    
    model = BaseLSTM(
        input_size=input_size,
        hidden_sizes=[128, 64],
        output_size=output_size,
        dropout_rate=0.2
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   ✅ Model created with {total_params:,} parameters")
    
    # Setup training
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=7, min_lr=1e-6
    )
    
    # Train model
    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        epochs=args.epochs, patience=args.patience,
        save_path=os.path.join(args.save_dir, 'base_lstm_best.pth')
    )
    
    # Plot training history
    if args.plot:
        plot_training_history(history)
    
    # Evaluate model
    y_pred, y_test, metrics = evaluate_model(model, test_loader, scaler_y, device)
    
    # Save model artifacts
    config = {
        'model_name': 'Base LSTM (PyTorch)',
        'framework': 'PyTorch',
        'seq_length': args.seq_length,
        'forecast_horizon': args.forecast_horizon,
        'features': feature_cols,
        'lstm_units': [128, 64],
        'dropout_rate': 0.2,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'epochs_trained': len(history['loss']),
        'test_metrics': {k: float(v) for k, v in metrics.items()},
        'timestamp': datetime.now().isoformat()
    }
    
    save_model_artifacts(model, scaler_X, scaler_y, config, args.save_dir)
    
    print("\n" + "="*60)
    print("🎉 BASE LSTM MODEL TRAINING COMPLETE!")
    print("="*60)
    print(f"Final Performance:")
    print(f"  • RMSE: {metrics['rmse']:.4f} kW")
    print(f"  • MAE:  {metrics['mae']:.4f} kW")
    print(f"  • MAPE: {metrics['mape']:.4f}%")
    print(f"  • R²:   {metrics['r2_score']:.4f}")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Base LSTM for Power Forecasting')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, 
                        default='../data/preprocessed_power_data.csv',
                        help='Path to preprocessed data CSV')
    parser.add_argument('--seq_length', type=int, default=168,
                        help='Input sequence length (hours)')
    parser.add_argument('--forecast_horizon', type=int, default=24,
                        help='Output forecast horizon (hours)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')
    
    # Output parameters
    parser.add_argument('--save_dir', type=str, default='../model',
                        help='Directory to save model artifacts')
    parser.add_argument('--plot', action='store_true', default=True,
                        help='Generate training plots')
    
    args = parser.parse_args()
    
    main(args)
