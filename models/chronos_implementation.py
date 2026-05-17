"""
CHRONOS Implementation Module
Amazon's probabilistic forecasting with quantile predictions
Handles uncertainty quantification and risk management
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class ChronosForecaster:
    """
    CHRONOS Probabilistic Forecaster
    
    Amazon's transformer-based model for quantile forecasting
    Outputs full probability distributions, not just point estimates
    
    Attributes:
    -----------
    model : ChronosModel
        Pre-trained CHRONOS model
    quantiles : list
        Forecast quantiles (default: [0.1, 0.5, 0.9])
    input_width : int
        Context window size
    prediction_length : int
        Forecast horizon
    """
    
    def __init__(self, 
                 input_width: int = 60,
                 prediction_length: int = 7,
                 quantiles: List[float] = None):
        """
        Initialize CHRONOS Forecaster
        
        Parameters:
        -----------
        input_width : int
            Number of historical periods to use (default: 60 days)
        prediction_length : int
            Number of periods to forecast (default: 7 days)
        quantiles : list
            Quantiles to forecast (default: [0.1, 0.5, 0.9])
        """
        self.input_width = input_width
        self.prediction_length = prediction_length
        self.quantiles = quantiles or [0.1, 0.5, 0.9]
        self.scaler_params = {}
        
        # Initialize model
        try:
            from chronos import ChronosModel
            self.model = ChronosModel.from_pretrained(
                "amazon/chronos-t5-small",
                device_map='cpu'
            )
            self.model_loaded = True
        except Exception as e:
            print(f"Warning: CHRONOS not available. Using simulator. Error: {e}")
            self.model = None
            self.model_loaded = False
    
    def normalize(self, values: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Normalize values to [0, 1] range (required for CHRONOS)
        
        Parameters:
        -----------
        values : np.ndarray
            Raw values
        
        Returns:
        --------
        tuple : (normalized_values, scaling_params)
        """
        min_val = values.min()
        max_val = values.max()
        
        # Avoid division by zero
        if max_val == min_val:
            normalized = np.ones_like(values) * 0.5
        else:
            normalized = (values - min_val) / (max_val - min_val + 1e-8)
        
        scaling_params = {
            'min': min_val,
            'max': max_val,
            'range': max_val - min_val
        }
        
        return normalized, scaling_params
    
    def denormalize(self, normalized_values: np.ndarray,
                   scaling_params: Dict) -> np.ndarray:
        """
        Denormalize from [0, 1] back to original scale
        
        Parameters:
        -----------
        normalized_values : np.ndarray
            Normalized values (shape: [steps, quantiles])
        scaling_params : dict
            Scaling parameters
        
        Returns:
        --------
        np.ndarray : Original scale values
        """
        min_val = scaling_params['min']
        range_val = scaling_params['range']
        
        return normalized_values * range_val + min_val
    
    def prepare_context(self, df: pd.DataFrame,
                       target_col: str = 'order_qty') -> Tuple[np.ndarray, Dict]:
        """
        Prepare context window for forecasting
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        target_col : str
            Name of target column
        
        Returns:
        --------
        tuple : (context_normalized, scaling_params)
        """
        # Get last input_width values
        target_values = df[target_col].values[-self.input_width:]
        
        # Normalize
        context_normalized, scaling_params = self.normalize(target_values)
        self.scaler_params = scaling_params
        
        return context_normalized, scaling_params
    
    def forecast_with_model(self, context_normalized: np.ndarray) -> np.ndarray:
        """
        Generate quantile forecasts using CHRONOS
        
        Parameters:
        -----------
        context_normalized : np.ndarray
            Normalized context window
        
        Returns:
        --------
        np.ndarray : Quantile forecasts (shape: [prediction_length, num_quantiles])
        """
        if not self.model_loaded:
            return self._forecast_simulator(context_normalized)
        
        try:
            # Convert to tensor
            context_tensor = torch.tensor(
                [context_normalized],
                dtype=torch.float32
            )
            
            # Generate quantile forecasts
            with torch.no_grad():
                quantile_forecasts = self.model.forward(
                    context_tensor,
                    prediction_length=self.prediction_length,
                    quantiles=self.quantiles,
                    temperature=1.0
                )
            
            # Shape: (batch_size=1, prediction_length, num_quantiles)
            # Return shape: (prediction_length, num_quantiles)
            return quantile_forecasts[0].cpu().numpy()
        
        except Exception as e:
            print(f"Model error: {e}. Falling back to simulator.")
            return self._forecast_simulator(context_normalized)
    
    def _forecast_simulator(self, context_normalized: np.ndarray) -> np.ndarray:
        """
        Simulate quantile forecasts when model unavailable
        Uses trend + uncertainty around trend
        
        Parameters:
        -----------
        context_normalized : np.ndarray
            Input context
        
        Returns:
        --------
        np.ndarray : Simulated quantile forecasts (shape: [steps, num_quantiles])
        """
        # Calculate trend
        trend = np.polyfit(np.arange(len(context_normalized)),
                          context_normalized, 1)[0]
        
        # Calculate base level
        base_level = context_normalized[-1]
        
        # Generate quantile forecasts
        forecasts = []
        
        for step in range(self.prediction_length):
            # Base prediction
            base_pred = base_level + trend * (step + 1)
            
            # Add seasonal noise
            seasonal = 0.05 * np.sin(2 * np.pi * step / 7)
            base_pred = base_pred + seasonal
            
            # Create quantiles around base
            quantile_preds = []
            
            for q in self.quantiles:
                if q < 0.5:
                    # Lower quantiles: shift down
                    shift = (0.5 - q) * 0.1  # 5% uncertainty
                    pred = base_pred - shift
                elif q > 0.5:
                    # Upper quantiles: shift up
                    shift = (q - 0.5) * 0.1
                    pred = base_pred + shift
                else:
                    # Median: no shift
                    pred = base_pred
                
                # Clip to valid range
                pred = np.clip(pred, 0, 1)
                quantile_preds.append(pred)
            
            forecasts.append(quantile_preds)
        
        return np.array(forecasts)
    
    def extract_quantile_forecasts(self, quantile_forecasts: np.ndarray) -> Dict:
        """
        Extract specific quantiles from forecast array
        
        Parameters:
        -----------
        quantile_forecasts : np.ndarray
            Shape: (prediction_length, num_quantiles)
        
        Returns:
        --------
        dict : Named quantile forecasts
            - 'lower': 10th percentile
            - 'lower_quartile': 25th percentile
            - 'median': 50th percentile
            - 'upper_quartile': 75th percentile
            - 'upper': 90th percentile
        """
        result = {}
        
        for i, q in enumerate(self.quantiles):
            if q == 0.1:
                result['lower'] = quantile_forecasts[:, i]
            elif q == 0.25:
                result['lower_quartile'] = quantile_forecasts[:, i]
            elif q == 0.5:
                result['median'] = quantile_forecasts[:, i]
            elif q == 0.75:
                result['upper_quartile'] = quantile_forecasts[:, i]
            elif q == 0.9:
                result['upper'] = quantile_forecasts[:, i]
        
        return result
    
    def adjust_quantiles_for_covariates(self, quantile_forecasts: np.ndarray,
                                        future_covariates: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Adjust quantile forecasts based on future covariates
        
        Parameters:
        -----------
        quantile_forecasts : np.ndarray
            Base quantile forecasts
        future_covariates : np.ndarray or None
            Future covariate values
        
        Returns:
        --------
        np.ndarray : Adjusted quantile forecasts
        """
        if future_covariates is None:
            return quantile_forecasts
        
        adjusted = quantile_forecasts.copy()
        
        # Calculate covariate effect
        cov_mean = future_covariates.mean()
        cov_effect = (future_covariates - cov_mean) / (cov_mean + 1e-8)
        cov_adjustment = 1.0 + (cov_effect.mean() * 0.05)
        
        # Apply adjustment to all quantiles
        adjusted = adjusted * cov_adjustment
        adjusted = np.clip(adjusted, 0, 1)
        
        return adjusted
    
    def forecast(self, df: pd.DataFrame,
                target_col: str = 'order_qty',
                covariate_cols: Optional[List[str]] = None,
                use_covariates: bool = True) -> Dict:
        """
        Complete probabilistic forecasting pipeline
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe with features
        target_col : str
            Name of target column
        covariate_cols : list or None
            Covariate columns
        use_covariates : bool
            Whether to adjust for covariates
        
        Returns:
        --------
        dict : Forecast results
            - 'quantile_forecasts': Full quantile array
            - 'lower': 10th percentile
            - 'median': 50th percentile
            - 'upper': 90th percentile
            - 'confidence_interval_80': (lower, upper)
            - 'scaling_params': Normalization parameters
        """
        # Prepare context
        context_normalized, scaling_params = self.prepare_context(
            df, target_col
        )
        
        # Generate base quantile forecasts
        quantile_forecasts_normalized = self.forecast_with_model(context_normalized)
        
        # Adjust for covariates if available
        if use_covariates and covariate_cols:
            future_covs = df[covariate_cols].values[-self.prediction_length:] if covariate_cols[0] in df.columns else None
            if future_covs is not None:
                quantile_forecasts_normalized = self.adjust_quantiles_for_covariates(
                    quantile_forecasts_normalized,
                    future_covs
                )
        
        # Denormalize
        quantile_forecasts = self.denormalize(
            quantile_forecasts_normalized,
            scaling_params
        )
        
        # Extract named quantiles
        named_quantiles = self.extract_quantile_forecasts(quantile_forecasts)
        
        return {
            'quantile_forecasts': quantile_forecasts,
            'lower': named_quantiles.get('lower', quantile_forecasts[:, 0]),
            'lower_quartile': named_quantiles.get('lower_quartile'),
            'median': named_quantiles.get('median', quantile_forecasts[:, 1]),
            'upper_quartile': named_quantiles.get('upper_quartile'),
            'upper': named_quantiles.get('upper', quantile_forecasts[:, -1]),
            'confidence_interval_80': (
                named_quantiles.get('lower', quantile_forecasts[:, 0]),
                named_quantiles.get('upper', quantile_forecasts[:, -1])
            ),
            'quantiles': self.quantiles,
            'scaling_params': scaling_params,
            'prediction_length': self.prediction_length
        }


# Helper Functions

def calculate_safety_stock(quantile_forecasts: Dict,
                         holding_cost: float = 1.0,
                         stockout_cost: float = 10.0) -> Dict:
    """
    Determine optimal safety stock using CHRONOS uncertainty
    
    Parameters:
    -----------
    quantile_forecasts : dict
        CHRONOS forecast output with 'lower', 'median', 'upper'
    holding_cost : float
        Cost to hold one unit per period
    stockout_cost : float
        Cost of stockout (per unit)
    
    Returns:
    --------
    dict : Safety stock recommendations
        - 'conservative': Order at 90th percentile (safe)
        - 'balanced': Order at median (typical)
        - 'optimistic': Order at 10th percentile (risky)
    """
    median = quantile_forecasts['median']
    lower = quantile_forecasts['lower']
    upper = quantile_forecasts['upper']
    
    # Service level analysis
    # E[Cost] = holding_cost * overage + stockout_cost * underage
    service_level = stockout_cost / (holding_cost + stockout_cost)
    # service_level ≈ 0.91 (optimal at ~91st percentile)
    
    return {
        'conservative': upper,  # 90th percentile
        'optimal': median + (upper - median) * (service_level - 0.5),
        'balanced': median,
        'optimistic': lower  # 10th percentile
    }


def interpret_quantile_forecast(forecast_result: Dict, actual_value: Optional[float] = None) -> str:
    """
    Generate human-readable interpretation
    
    Parameters:
    -----------
    forecast_result : dict
        CHRONOS forecast output
    actual_value : float or None
        Actual observed value (for validation)
    
    Returns:
    --------
    str : Interpretation text
    """
    median = forecast_result['median'][0]  # First day
    lower = forecast_result['lower'][0]
    upper = forecast_result['upper'][0]
    
    text = f"Day 1 Forecast:\n"
    text += f"  Most Likely: {median:.1f} units\n"
    text += f"  80% Confidence: [{lower:.1f}, {upper:.1f}]\n"
    
    if actual_value is not None:
        if lower <= actual_value <= upper:
            text += f"  ✓ Actual {actual_value:.1f} within prediction interval\n"
        else:
            text += f"  ✗ Actual {actual_value:.1f} OUTSIDE prediction interval\n"
    
    uncertainty = upper - lower
    if uncertainty < median * 0.2:
        text += f"  Confidence: High (narrow interval)\n"
    elif uncertainty < median * 0.5:
        text += f"  Confidence: Moderate\n"
    else:
        text += f"  Confidence: Low (wide interval)\n"
    
    return text


def compare_with_timesfm(chronos_result: Dict,
                         timesfm_forecast: np.ndarray) -> Dict:
    """
    Compare CHRONOS probabilistic vs TimesFM point forecast
    
    Parameters:
    -----------
    chronos_result : dict
        CHRONOS forecast output
    timesfm_forecast : np.ndarray
        TimesFM point forecast
    
    Returns:
    --------
    dict : Comparison analysis
    """
    chronos_median = chronos_result['median']
    chronos_lower = chronos_result['lower']
    chronos_upper = chronos_result['upper']
    
    # Check if TimesFM within CHRONOS interval
    within_interval = (timesfm_forecast >= chronos_lower) & (timesfm_forecast <= chronos_upper)
    
    # Calculate agreement
    agreement = np.mean(within_interval) * 100
    
    # Calculate differences
    avg_diff = np.mean(np.abs(chronos_median - timesfm_forecast))
    max_diff = np.max(np.abs(chronos_median - timesfm_forecast))
    
    return {
        'chronos_median': chronos_median,
        'timesfm_forecast': timesfm_forecast,
        'agreement_percentage': agreement,
        'average_difference': avg_diff,
        'max_difference': max_diff,
        'consensus': 'Strong' if agreement > 80 else 'Moderate' if agreement > 60 else 'Weak'
    }


# Example Usage
if __name__ == "__main__":
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range('2025-01-01', periods=100, freq='D')
    df = pd.DataFrame({
        'timestamp': dates,
        'order_qty': np.random.poisson(150, 100) + np.arange(100) + np.random.normal(0, 10, 100),
        'temperature_c': 20 + 10 * np.sin(np.arange(100) * 2 * np.pi / 30) + np.random.normal(0, 2, 100),
    })
    df.set_index('timestamp', inplace=True)
    
    # Initialize forecaster with custom quantiles
    print("Initializing CHRONOS Forecaster...")
    forecaster = ChronosForecaster(
        input_width=60,
        prediction_length=7,
        quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]
    )
    
    # Generate probabilistic forecast
    print("Generating probabilistic forecast...")
    results = forecaster.forecast(
        df,
        target_col='order_qty',
        covariate_cols=['temperature_c'],
        use_covariates=True
    )
    
    # Print results
    print("\nCHRONOS Forecast Results:")
    print("─" * 80)
    print(f"Next 7 Days Forecast (with 80% confidence intervals):")
    print(f"\n{'Day':<6} {'10th%':<10} {'25th%':<10} {'Median':<10} {'75th%':<10} {'90th%':<10}")
    print("─" * 80)
    
    for i in range(len(results['median'])):
        print(f"{i+1:<6} {results['lower'][i]:<10.1f} {results['lower_quartile'][i]:<10.1f} "
              f"{results['median'][i]:<10.1f} {results['upper_quartile'][i]:<10.1f} {results['upper'][i]:<10.1f}")
    
    # Calculate safety stock recommendations
    print("\n\nSafety Stock Analysis:")
    print("─" * 80)
    safety_stock = calculate_safety_stock(results, holding_cost=1, stockout_cost=10)
    
    print(f"Conservative (90th percentile):     {safety_stock['conservative'][0]:.1f}")
    print(f"Optimal (service level ~91%):       {safety_stock['optimal'][0]:.1f}")
    print(f"Balanced (50th percentile/median):  {safety_stock['balanced'][0]:.1f}")
    print(f"Optimistic (10th percentile):       {safety_stock['optimistic'][0]:.1f}")
    
    # Interpretation
    print("\n\nInterpretation:")
    print("─" * 80)
    print(interpret_quantile_forecast(results))
