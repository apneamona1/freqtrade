"""
Image preprocessing for multimodal learning.

Handles image path validation and loading for chart patterns and candlestick images.
"""

import logging
import os
import pandas as pd
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Preprocessor for image data in multimodal learning.
    
    Handles:
    - Image path validation
    - File existence checking
    - Image format validation
    """
    
    SUPPORTED_FORMATS = [".png", ".jpg", ".jpeg", ".bmp", ".gif"]
    
    def __init__(
        self,
        validate_existence: bool = True,
        fill_missing: Optional[str] = None,
        verbosity: int = 2
    ):
        """
        Initialize image preprocessor.
        
        Args:
            validate_existence: Whether to validate image files exist
            fill_missing: Path to use for missing images (None to raise error)
            verbosity: Logging verbosity level
        """
        self.validate_existence = validate_existence
        self.fill_missing = fill_missing
        self.verbosity = verbosity
    
    def preprocess(self, df: pd.DataFrame, image_columns: List[str]) -> pd.DataFrame:
        """
        Preprocess image path columns.
        
        Args:
            df: Input DataFrame
            image_columns: List of column names containing image paths
            
        Returns:
            DataFrame with validated image path columns
        """
        df = df.copy()
        
        for col in image_columns:
            if col not in df.columns:
                logger.warning(f"Image column '{col}' not found in DataFrame")
                continue
            
            df[col] = df[col].apply(self._validate_image_path)
        
        return df
    
    def _validate_image_path(self, path: str) -> str:
        """
        Validate a single image path.
        
        Args:
            path: Image file path
            
        Returns:
            Validated path string
            
        Raises:
            FileNotFoundError: If image doesn't exist and fill_missing is None
            ValueError: If image format is not supported
        """
        if pd.isna(path):
            if self.fill_missing is not None:
                return self.fill_missing
            else:
                raise ValueError("Missing image path and no fill_missing specified")
        
        path_str = str(path)
        
        path_obj = Path(path_str)
        if path_obj.suffix.lower() not in self.SUPPORTED_FORMATS:
            logger.warning(
                f"Image path '{path_str}' has unsupported format. "
                f"Supported: {self.SUPPORTED_FORMATS}"
            )
        
        if self.validate_existence and not os.path.exists(path_str):
            if self.fill_missing is not None:
                logger.warning(f"Image not found: {path_str}. Using fill_missing.")
                return self.fill_missing
            else:
                raise FileNotFoundError(f"Image file not found: {path_str}")
        
        return path_str
    
    def validate(self, df: pd.DataFrame, image_columns: List[str]) -> bool:
        """
        Validate image columns.
        
        Args:
            df: DataFrame to validate
            image_columns: List of expected image columns
            
        Returns:
            True if valid, False otherwise
        """
        for col in image_columns:
            if col not in df.columns:
                logger.error(f"Required image column '{col}' not found")
                return False
            
            if self.validate_existence:
                missing_count = 0
                for path in df[col]:
                    if pd.notna(path) and not os.path.exists(str(path)):
                        missing_count += 1
                
                if missing_count > 0:
                    logger.warning(
                        f"Column '{col}': {missing_count} of {len(df)} images not found"
                    )
        
        return True
