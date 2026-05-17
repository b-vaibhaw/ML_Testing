"""
Metrics Calculation Module
All error metrics for time series forecasting evaluation
MAPE, WMAPE, RMSE, MAE, MASE, etc.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class MetricsCalculator:
    """
    Comprehensive metrics calculator for time series forecasting
    
    Calculates all standard error metrics and provides
    interpretation and comparison capabilities
    """
    
    @staticmethod
    def calculate_mape(actual: np.ndarray, forecast: np.ndarray) -> float:
        """
        Mean Absolute Percentage Error
        
        Formula: MAPE = (1/n) × Σ |Actual_t - Forecast_t| / |Actual_t| × 100
        """
        # Avoid division by zero
        mask = actual != 0
        
        if mask.sum() == 0:
            return float('inf')
        
        # Calculate percentage errors
        ape = np.abs((actual[mask] - forecast[mask]) / actual[mask]) * 100
        
        return np.mean(ape)
    
    @staticmethod
    def calculate_wmape(actual: np.ndarray, forecast: np.ndarray) -> float:
        """
        Weighted Mean Absolute Percentage Error
        
        Formula: WMAPE = Σ |Actual_t - Forecast_t| / Σ |Actual_t| × 100
        """
        # Handle edge case
        denominator = np.sum(np.abs(actual))
        if denominator == 0:
            return float('inf')
        
        numerator = np.sum(np.abs(actual - forecast))
        
        return (numerator / denominator) * 100
    
    @staticmethod
    def calculate_rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
        """
        Root Mean Squared Error
        """
        mse = np.mean((actual - forecast) ** 2)
        return np.sqrt(mse)
    
    @staticmethod
    def calculate_mae(actual: np.ndarray, forecast: np.ndarray) -> float:
        """
        Mean Absolute Error
        """
        return np.mean(np.abs(actual - forecast))
    
    @staticmethod
    def calculate_mase(actual: np.ndarray, forecast: np.ndarray,
                      seasonality: int = 7) -> float:
        """
        Mean Absolute Scaled Error
        """
        mae = np.mean(np.abs(actual - forecast))
        
        # Seasonal naive error
        seasonal_errors = np.abs(
            actual[seasonality:] - actual[:-seasonality]
        )
        seasonal_mae = np.mean(seasonal_errors)
        
        if seasonal_mae == 0:
            return float('inf')
        
        return mae / seasonal_mae
    
    @staticmethod
    def calculate_directional_accuracy(actual: np.ndarray,
                                      forecast: np.ndarray) -> float:
        """
        Directional Accuracy
        """
        # Calculate changes
        actual_changes = np.diff(actual)
        forecast_changes = np.diff(forecast)
        
        # Count correct directions
        correct = np.sum(np.sign(actual_changes) == np.sign(forecast_changes))
        
        if len(actual_changes) == 0:
            return 0.0
            
        return (correct / len(actual_changes)) * 100
    
    @staticmethod
    def calculate_mean_error(actual: np.ndarray, forecast: np.ndarray) -> float:
        """
        Mean Error (Signed)
        """
        return np.mean(actual - forecast)
    
    @staticmethod
    def calculate_all_metrics(actual: np.ndarray,
                             forecast: np.ndarray,
                             seasonality: int = 7) -> Dict:
        """
        Calculate all metrics at once
        """
        return {
            'MAPE': MetricsCalculator.calculate_mape(actual, forecast),
            'WMAPE': MetricsCalculator.calculate_wmape(actual, forecast),
            'RMSE': MetricsCalculator.calculate_rmse(actual, forecast),
            'MAE': MetricsCalculator.calculate_mae(actual, forecast),
            'MASE': MetricsCalculator.calculate_mase(actual, forecast, seasonality),
            'DA': MetricsCalculator.calculate_directional_accuracy(actual, forecast),
            'ME': MetricsCalculator.calculate_mean_error(actual, forecast)
        }


class MetricsInterpreter:
    """
    Interpret metrics for business decision-making
    """
    
    @staticmethod
    def interpret_mape(mape: float) -> Tuple[str, str]:
        """
        Interpret MAPE value
        """
        if mape < 5:
            return "Excellent", "Highly accurate forecast"
        elif mape < 10:
            return "Very Good", "Good accuracy, suitable for most uses"
        elif mape < 20:
            return "Good", "Acceptable accuracy"
        elif mape < 50:
            return "Fair", "Moderate accuracy"
        else:
            return "Poor", "Low accuracy, needs improvement"
    
    @staticmethod
    def interpret_wmape(wmape: float) -> Tuple[str, str]:
        """
        Interpret WMAPE value
        """
        if wmape < 5:
            return "Excellent", "Low business impact from forecast errors"
        elif wmape < 10:
            return "Good", "Acceptable business impact"
        elif wmape < 20:
            return "Fair", "Moderate business impact"
        else:
            return "Poor", "Significant business impact"
    
    @staticmethod
    def get_recommendations(metrics: Dict) -> list:
        """
        Get improvement recommendations based on metrics
        """
        recommendations = []
        
        mape = metrics.get('MAPE', float('inf'))
        wmape = metrics.get('WMAPE', float('inf'))
        mae = metrics.get('MAE', float('inf'))
        rmse = metrics.get('RMSE', float('inf'))
        da = metrics.get('DA', 50)
        
        # MAPE recommendations
        if mape > 50:
            recommendations.append(
                "🔴 CRITICAL: MAPE > 50%. Check data quality and consider "
                "different modeling approach."
            )
        elif mape > 20:
            recommendations.append(
                "🟡 Improvement needed: MAPE > 20%. Add covariates or use "
                "more sophisticated model."
            )
        
        # WMAPE vs MAPE comparison
        if wmape > mape * 1.5:
            recommendations.append(
                "⚠️ Large forecast errors on big orders. Focus on improving "
                "high-value predictions."
            )
        
        # RMSE vs MAE
        if mae > 0 and (rmse / mae) > 1.5:
            recommendations.append(
                "⚠️ High outlier sensitivity. RMSE >> MAE suggests occasional "
                "very large errors."
            )
        
        # Directional accuracy
        if da < 60:
            recommendations.append(
                "⚠️ Directional accuracy < 60%. Model struggles with trend changes."
            )
        
        if not recommendations:
            recommendations.append("✓ Good performance across all metrics!")
        
        return recommendations


class MetricsComparison:
    """
    Compare multiple model forecasts
    """
    
    @staticmethod
    def compare_models(actual: np.ndarray,
                      forecasts: Dict[str, np.ndarray]) -> pd.DataFrame:
        """
        Compare multiple models
        """
        results = []
        
        for model_name, forecast in forecasts.items():
            metrics = MetricsCalculator.calculate_all_metrics(actual, forecast)
            metrics['Model'] = model_name
            results.append(metrics)
        
        df = pd.DataFrame(results)
        
        # Reorder columns
        cols = ['Model'] + [c for c in df.columns if c != 'Model']
        df = df[cols]
        
        return df.sort_values('MAPE')
    
    @staticmethod
    def find_best_model(comparison_df: pd.DataFrame,
                       metric: str = 'MAPE') -> Tuple[str, float]:
        """
        Find best model by metric
        """
        best_idx = comparison_df[metric].idxmin()
        best_model = comparison_df.loc[best_idx]
        
        return best_model['Model'], best_model[metric]
    
    @staticmethod
    def consensus_forecast(forecasts: Dict[str, np.ndarray],
                          weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Create weighted ensemble forecast
        """
        if weights is None:
            weights = {name: 1/len(forecasts) for name in forecasts.keys()}
        
        # Normalize weights
        total_weight = sum(weights.values())
        weights = {k: v/total_weight for k, v in weights.items()}
        
        # Create ensemble
        ensemble = np.zeros_like(list(forecasts.values())[0], dtype=float)
        
        for model_name, forecast in forecasts.items():
            weight = weights.get(model_name, 0)
            ensemble += weight * forecast
        
        return ensemble


# Aliases for backwards compatibility / direct importing
calculate_mape = MetricsCalculator.calculate_mape
calculate_wmape = MetricsCalculator.calculate_wmape
calculate_rmse = MetricsCalculator.calculate_rmse
calculate_mae = MetricsCalculator.calculate_mae
calculate_mase = MetricsCalculator.calculate_mase
calculate_directional_accuracy = MetricsCalculator.calculate_directional_accuracy
calculate_mean_error = MetricsCalculator.calculate_mean_error
