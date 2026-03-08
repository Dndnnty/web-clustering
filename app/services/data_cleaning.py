"""
Data Cleaning Service
Handles the data cleaning process
"""

import pandas as pd
import numpy as np
from app.models.database import get_db


def clean_data(df, session_id):
    """
    Perform data cleaning on the uploaded dataframe.
    
    Args:
        df: pandas DataFrame from uploaded Excel file
        session_id: The session ID for this upload
        
    Returns:
        dict: Statistics about the cleaning process
    """
    # Store original shape
    original_rows = df.shape[0]
    original_cols = df.shape[1]
    
    # Track missing values filled
    missing_filled = 0
    
    # Remove duplicates
    df_cleaned = df.drop_duplicates(keep='first')
    duplicates_removed = original_rows - df_cleaned.shape[0]
    
    # Handle missing values for ADDRESS R1 and REGENCY/DISTRICT
    missing_cols = ['ADDRESS R1', 'REGENCY/DISTRICT']
    for col in missing_cols:
        if col in df_cleaned.columns:
            missing_count = df_cleaned[col].isnull().sum()
            if missing_count > 0:
                df_cleaned[col] = df_cleaned[col].fillna('Unknown')
                missing_filled += missing_count
    
    # Standardize string columns (trim spaces)
    string_cols = ['DISTRIBUTOR', 'AREA', 'RETAILER NAME (R1)', 'ADDRESS R1', 
                   'REGENCY/DISTRICT', 'PRODUCT', 'JENIS PESTISIDA', 'PACKAGING']
    for col in string_cols:
        if col in df_cleaned.columns:
            df_cleaned[col] = df_cleaned[col].astype(str).str.strip()
    
    # Data validation
    invalid_year_count = 0
    invalid_volume_count = 0
    
    if 'YEAR' in df_cleaned.columns:
        valid_years = df_cleaned['YEAR'].between(2000, 2030)
        invalid_year_count = int((~valid_years).sum())
    
    if 'VOLUME (L/KG)' in df_cleaned.columns:
        valid_volume = df_cleaned['VOLUME (L/KG)'] > 0
        invalid_volume_count = int((~valid_volume).sum())
    
    # Calculate statistics - convert all numpy types to Python native types
    stats = {
        'original_rows': int(original_rows),
        'duplicate_rows_removed': int(duplicates_removed),
        'missing_values_filled': int(missing_filled),
        'final_rows': int(df_cleaned.shape[0]),
        'total_columns': int(original_cols),
        'year_min': int(df_cleaned['YEAR'].min()) if 'YEAR' in df_cleaned.columns else 0,
        'year_max': int(df_cleaned['YEAR'].max()) if 'YEAR' in df_cleaned.columns else 0,
        'volume_min': float(df_cleaned['VOLUME (L/KG)'].min()) if 'VOLUME (L/KG)' in df_cleaned.columns else 0.0,
        'volume_max': float(df_cleaned['VOLUME (L/KG)'].max()) if 'VOLUME (L/KG)' in df_cleaned.columns else 0.0,
        'invalid_year_count': int(invalid_year_count),
        'invalid_volume_count': int(invalid_volume_count),
        'unique_years': int(df_cleaned['YEAR'].nunique()) if 'YEAR' in df_cleaned.columns else 0,
        'unique_months': int(df_cleaned['MONTH'].nunique()) if 'MONTH' in df_cleaned.columns else 0,
        'unique_distributors': int(df_cleaned['DISTRIBUTOR'].nunique()) if 'DISTRIBUTOR' in df_cleaned.columns else 0,
        'unique_areas': int(df_cleaned['AREA'].nunique()) if 'AREA' in df_cleaned.columns else 0,
        'unique_products': int(df_cleaned['PRODUCT'].nunique()) if 'PRODUCT' in df_cleaned.columns else 0,
        'unique_packaging': int(df_cleaned['PACKAGING'].nunique()) if 'PACKAGING' in df_cleaned.columns else 0,
        'unique_retailers': int(df_cleaned['RETAILER NAME (R1)'].nunique()) if 'RETAILER NAME (R1)' in df_cleaned.columns else 0,
    }
    
    # Save cleaned data to database
    save_cleaned_data_to_db(df_cleaned, session_id)
    
    return stats, df_cleaned


def save_cleaned_data_to_db(df, session_id):
    """Save cleaned data to database."""
    db = get_db()
    
    # Column mapping from DataFrame to database
    col_mapping = {
        'DISTRIBUTOR': 'distributor',
        'AREA': 'area',
        'RETAILER NAME (R1)': 'retailer_name',
        'ADDRESS R1': 'address',
        'REGENCY/DISTRICT': 'regency_district',
        'YEAR': 'year',
        'MONTH': 'month',
        'PRODUCT': 'product',
        'JENIS PESTISIDA': 'jenis_pestisida',
        'PACKAGING': 'packaging',
        'VOLUME (L/KG)': 'volume'
    }
    
    for _, row in df.iterrows():
        db.execute('''
            INSERT INTO cleaned_data (
                session_id, distributor, area, retailer_name, address, regency_district,
                year, month, product, jenis_pestisida, packaging, volume
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id,
            row.get('DISTRIBUTOR', ''),
            row.get('AREA', ''),
            row.get('RETAILER NAME (R1)', ''),
            row.get('ADDRESS R1', ''),
            row.get('REGENCY/DISTRICT', ''),
            row.get('YEAR', 0),
            row.get('MONTH', 0),
            row.get('PRODUCT', ''),
            row.get('JENIS PESTISIDA', ''),
            row.get('PACKAGING', ''),
            row.get('VOLUME (L/KG)', 0)
        ))
    
    db.commit()


def get_cleaned_data_sample(session_id, limit=10):
    """Get sample of cleaned data from database."""
    db = get_db()
    rows = db.execute(
        '''SELECT * FROM cleaned_data WHERE session_id = ? LIMIT ?''',
        (session_id, limit)
    ).fetchall()
    
    return [dict(row) for row in rows]
