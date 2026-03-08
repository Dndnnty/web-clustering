"""
Preprocessing Service
Handles data preprocessing and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from app.models.database import get_db


def preprocess_data(session_id):
    """
    Perform data preprocessing for clustering.
    
    Args:
        session_id: The session ID
        
    Returns:
        tuple: (preprocessing_stats, scaled_features_df)
    """
    # Get cleaned data from database
    db = get_db()
    rows = db.execute(
        'SELECT * FROM cleaned_data WHERE session_id = ?',
        (session_id,)
    ).fetchall()
    
    # Convert to DataFrame
    df_cleaned = pd.DataFrame([dict(row) for row in rows])
    
    # Select relevant columns
    relevant_cols = ['retailer_name', 'jenis_pestisida', 'packaging', 'volume']
    df_subset = df_cleaned[relevant_cols].copy()
    
    # Aggregate by retailer name
    df_grouped = df_subset.groupby('retailer_name').agg({
        'jenis_pestisida': lambda x: ', '.join(x.dropna().unique()),
        'packaging': lambda x: ', '.join(x.dropna().unique()),
        'volume': 'sum'
    }).reset_index()
    
    df_grouped.columns = ['retailer_name', 'jenis_pestisida', 'packaging', 'total_volume']
    
    # Feature engineering
    df_clustering = df_grouped.copy()
    
    # Count unique pesticide types per retailer
    df_clustering['num_pesticide_types'] = df_clustering['jenis_pestisida'].apply(
        lambda x: len(str(x).split(',')) if pd.notna(x) and x else 1
    )
    
    # Count unique packaging types per retailer
    df_clustering['num_packaging_types'] = df_clustering['packaging'].apply(
        lambda x: len(str(x).split(',')) if pd.notna(x) and x else 1
    )
    
    # Average volume per transaction
    df_clustering['avg_volume'] = df_clustering['total_volume'] / (
        df_clustering['num_pesticide_types'] * df_clustering['num_packaging_types']
    )
    
    # Fill any NaN with 0
    df_clustering = df_clustering.fillna(0)
    
    # Select numerical features for clustering
    clustering_features = ['total_volume', 'num_pesticide_types', 'num_packaging_types', 'avg_volume']
    X_features = df_clustering[clustering_features].copy()
    
    # Normalize using StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_features)
    X_scaled_df = pd.DataFrame(
        X_scaled,
        columns=clustering_features,
        index=df_clustering.index
    )
    
    # Calculate preprocessing statistics - convert all to Python native types
    stats = {
        'total_unique_retailers': int(len(df_clustering)),
        'features_count': int(len(clustering_features)),
        'total_volume_min': float(X_features['total_volume'].min()),
        'total_volume_max': float(X_features['total_volume'].max()),
        'total_volume_mean': float(X_features['total_volume'].mean()),
        'total_volume_std': float(X_features['total_volume'].std()),
        'num_pesticide_min': float(X_features['num_pesticide_types'].min()),
        'num_pesticide_max': float(X_features['num_pesticide_types'].max()),
        'num_pesticide_mean': float(X_features['num_pesticide_types'].mean()),
        'num_pesticide_std': float(X_features['num_pesticide_types'].std()),
        'num_packaging_min': float(X_features['num_packaging_types'].min()),
        'num_packaging_max': float(X_features['num_packaging_types'].max()),
        'num_packaging_mean': float(X_features['num_packaging_types'].mean()),
        'num_packaging_std': float(X_features['num_packaging_types'].std()),
        'avg_volume_min': float(X_features['avg_volume'].min()),
        'avg_volume_max': float(X_features['avg_volume'].max()),
        'avg_volume_mean': float(X_features['avg_volume'].mean()),
        'avg_volume_std': float(X_features['avg_volume'].std()),
        'scaler_mean_total_volume': float(scaler.mean_[0]),
        'scaler_mean_num_pesticide': float(scaler.mean_[1]),
        'scaler_mean_num_packaging': float(scaler.mean_[2]),
        'scaler_mean_avg_volume': float(scaler.mean_[3]),
        'scaler_scale_total_volume': float(scaler.scale_[0]),
        'scaler_scale_num_pesticide': float(scaler.scale_[1]),
        'scaler_scale_num_packaging': float(scaler.scale_[2]),
        'scaler_scale_avg_volume': float(scaler.scale_[3]),
    }
    
    # Save aggregated data to database
    save_aggregated_data_to_db(df_clustering, session_id)
    
    # Save scaled features to database
    save_scaled_features_to_db(df_clustering, X_scaled_df, session_id)
    
    return stats, df_clustering, X_scaled_df


def save_aggregated_data_to_db(df, session_id):
    """Save aggregated retailer data to database."""
    db = get_db()
    
    # Clear existing data for this session
    db.execute('DELETE FROM aggregated_retailer_data WHERE session_id = ?', (session_id,))
    
    for _, row in df.iterrows():
        db.execute('''
            INSERT INTO aggregated_retailer_data (
                session_id, retailer_name, jenis_pestisida, packaging,
                total_volume, num_pesticide_types, num_packaging_types, avg_volume
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id,
            row['retailer_name'],
            row['jenis_pestisida'],
            row['packaging'],
            row['total_volume'],
            row['num_pesticide_types'],
            row['num_packaging_types'],
            row['avg_volume']
        ))
    
    db.commit()


def save_scaled_features_to_db(df_original, df_scaled, session_id):
    """Save scaled features to database."""
    db = get_db()
    
    # Clear existing data for this session
    db.execute('DELETE FROM scaled_features WHERE session_id = ?', (session_id,))
    
    # Get retailer IDs from aggregated_retailer_data
    retailers = db.execute(
        'SELECT id, retailer_name FROM aggregated_retailer_data WHERE session_id = ?',
        (session_id,)
    ).fetchall()
    
    retailer_id_map = {row['retailer_name']: row['id'] for row in retailers}
    
    for idx, row in df_scaled.iterrows():
        retailer_name = df_original.iloc[idx]['retailer_name']
        retailer_id = retailer_id_map.get(retailer_name, 0)
        
        db.execute('''
            INSERT INTO scaled_features (
                session_id, retailer_id, retailer_name,
                total_volume_scaled, num_pesticide_types_scaled,
                num_packaging_types_scaled, avg_volume_scaled
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id,
            retailer_id,
            retailer_name,
            row['total_volume'],
            row['num_pesticide_types'],
            row['num_packaging_types'],
            row['avg_volume']
        ))
    
    db.commit()


def get_aggregated_data_sample(session_id, limit=10):
    """Get sample of aggregated data from database."""
    db = get_db()
    rows = db.execute(
        '''SELECT * FROM aggregated_retailer_data WHERE session_id = ? LIMIT ?''',
        (session_id, limit)
    ).fetchall()
    
    return [dict(row) for row in rows]
