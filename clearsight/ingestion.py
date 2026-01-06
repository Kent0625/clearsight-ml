import pandas as pd
import io
from typing import Optional, List

class DataIngestionError(Exception):
    """Custom exception for ingestion-related errors with user-friendly messages."""
    pass

class DataIngestor:
    """
    Handles loading tabular data from CSV files.
    Focuses on robustness and clear communication for non-technical users.
    """
    
    def __init__(self):
        self.common_encodings = ['utf-8', 'latin1', 'cp1252', 'utf-16']

    def load_csv(self, file_path: str) -> pd.DataFrame:
        """
        Attempts to load a CSV file, handling various encodings and basic validations.
        """
        df = None
        last_error = ""

        # Try common encodings
        for encoding in self.common_encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                break
            except (UnicodeDecodeError, pd.errors.ParserError) as e:
                last_error = str(e)
                continue
        
        if df is None:
            raise DataIngestionError(
                f"Could not read the file. Please ensure it is a valid CSV. (Error: {last_error})"
            )

        if df.empty:
            raise DataIngestionError("The uploaded file is empty. Please provide a file with data.")

        # Cleanup and feature detection
        df = self._clean_column_names(df)
        df = self._detect_and_convert_dates(df)
        
        return df

    def _clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Removes leading/trailing whitespace and ensures names are strings."""
        df.columns = [str(col).strip() for col in df.columns]
        return df

    def _detect_and_convert_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Attempts to convert object columns to datetime if they look like dates.
        This helps the 'Decision Engine' later identify time-series tasks.
        """
        for col in df.select_dtypes(include=['object']):
            # Optimization: only check if the first non-null value looks like a date
            first_val = df[col].dropna().iloc[0] if not df[col].dropna().empty else None
            if first_val and isinstance(first_val, str):
                # Simple check for common date characters or length
                if any(char in first_val for char in ['-', '/', ':']) or len(first_val) >= 8:
                    try:
                        # Attempt conversion
                        converted = pd.to_datetime(df[col], errors='coerce')
                        # Only keep if it didn't fail for more than 50% of the data
                        if converted.isna().sum() < (len(df) * 0.5):
                            df[col] = converted
                    except (ValueError, TypeError):
                        continue
        return df

    def validate_schema(self, df: pd.DataFrame, required_columns: Optional[List[str]] = None):
        """
        Basic check to ensure the data has rows and columns.
        """
        if len(df.columns) < 2:
            raise DataIngestionError(
                "Your file only has one column. Please ensure it's a valid tabular dataset."
            )
        
        if required_columns:
            missing = [col for col in required_columns if col not in df.columns]
            if missing:
                raise DataIngestionError(f"Missing required information: {', '.join(missing)}")
