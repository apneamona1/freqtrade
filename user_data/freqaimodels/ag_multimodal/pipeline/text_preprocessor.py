"""
Text preprocessing for multimodal learning.

Handles text columns from news, social media, or other text sources.
"""

import logging
import pandas as pd
from typing import List, Optional

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Preprocessor for text data in multimodal learning.
    
    Handles:
    - Text cleaning and validation
    - Missing value handling
    - Text length normalization
    """
    
    def __init__(
        self,
        max_text_length: Optional[int] = None,
        fill_missing: str = "",
        verbosity: int = 2
    ):
        """
        Initialize text preprocessor.
        
        Args:
            max_text_length: Maximum text length (None for no limit)
            fill_missing: Value to fill missing text
            verbosity: Logging verbosity level
        """
        self.max_text_length = max_text_length
        self.fill_missing = fill_missing
        self.verbosity = verbosity
    
    def preprocess(self, df: pd.DataFrame, text_columns: List[str]) -> pd.DataFrame:
        """
        Preprocess text columns.
        
        Args:
            df: Input DataFrame
            text_columns: List of column names containing text
            
        Returns:
            DataFrame with preprocessed text columns
        """
        df = df.copy()
        
        for col in text_columns:
            if col not in df.columns:
                logger.warning(f"Text column '{col}' not found in DataFrame")
                continue
            
            df[col] = self._clean_text_column(df[col])
        
        return df
    
    def _clean_text_column(self, series: pd.Series) -> pd.Series:
        """
        Clean a text column.
        
        Args:
            series: Pandas Series containing text
            
        Returns:
            Cleaned Series
        """
        series = series.fillna(self.fill_missing)
        
        series = series.astype(str)
        
        if self.max_text_length:
            series = series.str[:self.max_text_length]
        
        series = series.str.strip()
        
        return series
    
    def validate(self, df: pd.DataFrame, text_columns: List[str]) -> bool:
        """
        Validate text columns.
        
        Args:
            df: DataFrame to validate
            text_columns: List of expected text columns
            
        Returns:
            True if valid, False otherwise
        """
        for col in text_columns:
            if col not in df.columns:
                logger.error(f"Required text column '{col}' not found")
                return False
        
        return True
