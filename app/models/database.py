"""
Database models and initialization for SQLite3
"""

import sqlite3
import os
from flask import g, current_app

def get_db():
    """Get database connection for current request."""
    if 'db' not in g:
        g.db = sqlite3.connect(
            current_app.config['DATABASE'],
            detect_types=sqlite3.PARSE_DECLTYPES
        )
        g.db.row_factory = sqlite3.Row
    return g.db

def close_db(e=None):
    """Close database connection."""
    db = g.pop('db', None)
    if db is not None:
        db.close()

def init_db(app):
    """Initialize the database with schema."""
    app.teardown_appcontext(close_db)
    
    db_path = app.config['DATABASE']
    
    # Check if database exists
    if not os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Create tables
        schema = '''
        -- Upload sessions table
        CREATE TABLE IF NOT EXISTS upload_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename VARCHAR(255) NOT NULL,
            original_filename VARCHAR(255) NOT NULL,
            upload_date DATETIME DEFAULT CURRENT_TIMESTAMP,
            file_size INTEGER,
            status VARCHAR(50) DEFAULT 'uploaded',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        -- Raw data table
        CREATE TABLE IF NOT EXISTS raw_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            distributor VARCHAR(255),
            area VARCHAR(255),
            retailer_name VARCHAR(255),
            address VARCHAR(500),
            regency_district VARCHAR(255),
            year INTEGER,
            month INTEGER,
            product VARCHAR(255),
            jenis_pestisida VARCHAR(255),
            packaging VARCHAR(100),
            volume REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE
        );

        -- Cleaned data table
        CREATE TABLE IF NOT EXISTS cleaned_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            distributor VARCHAR(255),
            area VARCHAR(255),
            retailer_name VARCHAR(255),
            address VARCHAR(500),
            regency_district VARCHAR(255),
            year INTEGER,
            month INTEGER,
            product VARCHAR(255),
            jenis_pestisida VARCHAR(255),
            packaging VARCHAR(100),
            volume REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE
        );

        -- Cleaning statistics table
        CREATE TABLE IF NOT EXISTS cleaning_statistics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL UNIQUE,
            original_rows INTEGER,
            duplicate_rows_removed INTEGER,
            missing_values_filled INTEGER,
            final_rows INTEGER,
            total_columns INTEGER,
            year_min INTEGER,
            year_max INTEGER,
            volume_min REAL,
            volume_max REAL,
            invalid_year_count INTEGER DEFAULT 0,
            invalid_volume_count INTEGER DEFAULT 0,
            unique_years INTEGER,
            unique_months INTEGER,
            unique_distributors INTEGER,
            unique_areas INTEGER,
            unique_products INTEGER,
            unique_packaging INTEGER,
            unique_retailers INTEGER,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE
        );

        -- Aggregated retailer data table
        CREATE TABLE IF NOT EXISTS aggregated_retailer_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            retailer_name VARCHAR(255) NOT NULL,
            jenis_pestisida TEXT,
            packaging TEXT,
            total_volume REAL,
            num_pesticide_types INTEGER,
            num_packaging_types INTEGER,
            avg_volume REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE
        );

        -- Preprocessing statistics table
        CREATE TABLE IF NOT EXISTS preprocessing_statistics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL UNIQUE,
            total_unique_retailers INTEGER,
            features_count INTEGER DEFAULT 4,
            total_volume_min REAL,
            total_volume_max REAL,
            total_volume_mean REAL,
            total_volume_std REAL,
            num_pesticide_min REAL,
            num_pesticide_max REAL,
            num_pesticide_mean REAL,
            num_pesticide_std REAL,
            num_packaging_min REAL,
            num_packaging_max REAL,
            num_packaging_mean REAL,
            num_packaging_std REAL,
            avg_volume_min REAL,
            avg_volume_max REAL,
            avg_volume_mean REAL,
            avg_volume_std REAL,
            scaler_mean_total_volume REAL,
            scaler_mean_num_pesticide REAL,
            scaler_mean_num_packaging REAL,
            scaler_mean_avg_volume REAL,
            scaler_scale_total_volume REAL,
            scaler_scale_num_pesticide REAL,
            scaler_scale_num_packaging REAL,
            scaler_scale_avg_volume REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE
        );

        -- Scaled features table
        CREATE TABLE IF NOT EXISTS scaled_features (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            retailer_id INTEGER NOT NULL,
            retailer_name VARCHAR(255) NOT NULL,
            total_volume_scaled REAL,
            num_pesticide_types_scaled REAL,
            num_packaging_types_scaled REAL,
            avg_volume_scaled REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE,
            FOREIGN KEY (retailer_id) REFERENCES aggregated_retailer_data(id) ON DELETE CASCADE
        );

        -- Clustering results table
        CREATE TABLE IF NOT EXISTS clustering_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            retailer_id INTEGER NOT NULL,
            retailer_name VARCHAR(255) NOT NULL,
            hac_cluster INTEGER,
            kmedoids_cluster INTEGER,
            total_volume REAL,
            num_pesticide_types INTEGER,
            num_packaging_types INTEGER,
            avg_volume REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE,
            FOREIGN KEY (retailer_id) REFERENCES aggregated_retailer_data(id) ON DELETE CASCADE
        );

        -- Clustering metrics table
        CREATE TABLE IF NOT EXISTS clustering_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL UNIQUE,
            hac_num_clusters INTEGER DEFAULT 3,
            hac_silhouette_score REAL,
            hac_davies_bouldin_index REAL,
            hac_linkage_method VARCHAR(50) DEFAULT 'ward',
            hac_distance_metric VARCHAR(50) DEFAULT 'euclidean',
            kmedoids_num_clusters INTEGER DEFAULT 3,
            kmedoids_silhouette_score REAL,
            kmedoids_davies_bouldin_index REAL,
            kmedoids_method VARCHAR(50) DEFAULT 'PAM',
            kmedoids_distance_metric VARCHAR(50) DEFAULT 'euclidean',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE
        );

        -- Cluster summary HAC table
        CREATE TABLE IF NOT EXISTS cluster_summary_hac (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            cluster_id INTEGER NOT NULL,
            retailer_count INTEGER,
            percentage REAL,
            avg_total_volume REAL,
            sum_total_volume REAL,
            avg_pesticide_types REAL,
            avg_packaging_types REAL,
            avg_volume REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE,
            UNIQUE(session_id, cluster_id)
        );

        -- Cluster summary K-Medoids table
        CREATE TABLE IF NOT EXISTS cluster_summary_kmedoids (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            cluster_id INTEGER NOT NULL,
            retailer_count INTEGER,
            percentage REAL,
            avg_total_volume REAL,
            sum_total_volume REAL,
            avg_pesticide_types REAL,
            avg_packaging_types REAL,
            avg_volume REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE,
            UNIQUE(session_id, cluster_id)
        );

        -- Processing logs table
        CREATE TABLE IF NOT EXISTS processing_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            process_type VARCHAR(50) NOT NULL,
            status VARCHAR(50) NOT NULL,
            message TEXT,
            details TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(id) ON DELETE CASCADE
        );

        -- Create indexes
        CREATE INDEX IF NOT EXISTS idx_raw_data_session ON raw_data(session_id);
        CREATE INDEX IF NOT EXISTS idx_cleaned_data_session ON cleaned_data(session_id);
        CREATE INDEX IF NOT EXISTS idx_agg_retailer_session ON aggregated_retailer_data(session_id);
        CREATE INDEX IF NOT EXISTS idx_clustering_session ON clustering_results(session_id);
        '''
        
        cursor.executescript(schema)
        conn.commit()
        conn.close()


class SessionModel:
    """Model for upload sessions."""
    
    @staticmethod
    def create(filename, original_filename, file_size=0):
        """Create a new upload session."""
        db = get_db()
        cursor = db.execute(
            'INSERT INTO upload_sessions (filename, original_filename, file_size, status) VALUES (?, ?, ?, ?)',
            (filename, original_filename, file_size, 'uploaded')
        )
        db.commit()
        return cursor.lastrowid
    
    @staticmethod
    def get_by_id(session_id):
        """Get session by ID."""
        db = get_db()
        return db.execute(
            'SELECT * FROM upload_sessions WHERE id = ?',
            (session_id,)
        ).fetchone()
    
    @staticmethod
    def get_latest():
        """Get the latest session."""
        db = get_db()
        return db.execute(
            'SELECT * FROM upload_sessions ORDER BY id DESC LIMIT 1'
        ).fetchone()
    
    @staticmethod
    def get_all():
        """Get all sessions."""
        db = get_db()
        return db.execute(
            'SELECT * FROM upload_sessions ORDER BY id DESC'
        ).fetchall()
    
    @staticmethod
    def update_status(session_id, status):
        """Update session status."""
        db = get_db()
        db.execute(
            'UPDATE upload_sessions SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?',
            (status, session_id)
        )
        db.commit()


class CleaningStatisticsModel:
    """Model for cleaning statistics."""
    
    @staticmethod
    def create(session_id, stats):
        """Create cleaning statistics for a session."""
        db = get_db()
        db.execute('''
            INSERT INTO cleaning_statistics (
                session_id, original_rows, duplicate_rows_removed, missing_values_filled,
                final_rows, total_columns, year_min, year_max, volume_min, volume_max,
                invalid_year_count, invalid_volume_count, unique_years, unique_months,
                unique_distributors, unique_areas, unique_products, unique_packaging, unique_retailers
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id, stats['original_rows'], stats['duplicate_rows_removed'],
            stats['missing_values_filled'], stats['final_rows'], stats['total_columns'],
            stats['year_min'], stats['year_max'], stats['volume_min'], stats['volume_max'],
            stats.get('invalid_year_count', 0), stats.get('invalid_volume_count', 0),
            stats['unique_years'], stats['unique_months'], stats['unique_distributors'],
            stats['unique_areas'], stats['unique_products'], stats['unique_packaging'],
            stats['unique_retailers']
        ))
        db.commit()
    
    @staticmethod
    def get_by_session(session_id):
        """Get cleaning statistics by session ID."""
        db = get_db()
        return db.execute(
            'SELECT * FROM cleaning_statistics WHERE session_id = ?',
            (session_id,)
        ).fetchone()


class PreprocessingStatisticsModel:
    """Model for preprocessing statistics."""
    
    @staticmethod
    def create(session_id, stats):
        """Create preprocessing statistics for a session."""
        db = get_db()
        db.execute('''
            INSERT INTO preprocessing_statistics (
                session_id, total_unique_retailers, features_count,
                total_volume_min, total_volume_max, total_volume_mean, total_volume_std,
                num_pesticide_min, num_pesticide_max, num_pesticide_mean, num_pesticide_std,
                num_packaging_min, num_packaging_max, num_packaging_mean, num_packaging_std,
                avg_volume_min, avg_volume_max, avg_volume_mean, avg_volume_std,
                scaler_mean_total_volume, scaler_mean_num_pesticide, scaler_mean_num_packaging, scaler_mean_avg_volume,
                scaler_scale_total_volume, scaler_scale_num_pesticide, scaler_scale_num_packaging, scaler_scale_avg_volume
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id, stats['total_unique_retailers'], stats['features_count'],
            stats['total_volume_min'], stats['total_volume_max'], stats['total_volume_mean'], stats['total_volume_std'],
            stats['num_pesticide_min'], stats['num_pesticide_max'], stats['num_pesticide_mean'], stats['num_pesticide_std'],
            stats['num_packaging_min'], stats['num_packaging_max'], stats['num_packaging_mean'], stats['num_packaging_std'],
            stats['avg_volume_min'], stats['avg_volume_max'], stats['avg_volume_mean'], stats['avg_volume_std'],
            stats['scaler_mean_total_volume'], stats['scaler_mean_num_pesticide'], stats['scaler_mean_num_packaging'], stats['scaler_mean_avg_volume'],
            stats['scaler_scale_total_volume'], stats['scaler_scale_num_pesticide'], stats['scaler_scale_num_packaging'], stats['scaler_scale_avg_volume']
        ))
        db.commit()
    
    @staticmethod
    def get_by_session(session_id):
        """Get preprocessing statistics by session ID."""
        db = get_db()
        return db.execute(
            'SELECT * FROM preprocessing_statistics WHERE session_id = ?',
            (session_id,)
        ).fetchone()


class ClusteringMetricsModel:
    """Model for clustering metrics."""
    
    @staticmethod
    def create(session_id, metrics):
        """Create clustering metrics for a session."""
        db = get_db()
        db.execute('''
            INSERT INTO clustering_metrics (
                session_id, hac_num_clusters, hac_silhouette_score, hac_davies_bouldin_index,
                hac_linkage_method, hac_distance_metric,
                kmedoids_num_clusters, kmedoids_silhouette_score, kmedoids_davies_bouldin_index,
                kmedoids_method, kmedoids_distance_metric
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id, metrics['hac_num_clusters'], metrics['hac_silhouette_score'], metrics['hac_davies_bouldin_index'],
            metrics['hac_linkage_method'], metrics['hac_distance_metric'],
            metrics['kmedoids_num_clusters'], metrics['kmedoids_silhouette_score'], metrics['kmedoids_davies_bouldin_index'],
            metrics['kmedoids_method'], metrics['kmedoids_distance_metric']
        ))
        db.commit()
    
    @staticmethod
    def get_by_session(session_id):
        """Get clustering metrics by session ID."""
        db = get_db()
        return db.execute(
            'SELECT * FROM clustering_metrics WHERE session_id = ?',
            (session_id,)
        ).fetchone()


class ClusterSummaryModel:
    """Model for cluster summaries."""
    
    @staticmethod
    def create_hac(session_id, summaries):
        """Create HAC cluster summaries."""
        db = get_db()
        for summary in summaries:
            db.execute('''
                INSERT INTO cluster_summary_hac (
                    session_id, cluster_id, retailer_count, percentage,
                    avg_total_volume, sum_total_volume, avg_pesticide_types,
                    avg_packaging_types, avg_volume
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session_id, summary['cluster_id'], summary['retailer_count'], summary['percentage'],
                summary['avg_total_volume'], summary['sum_total_volume'], summary['avg_pesticide_types'],
                summary['avg_packaging_types'], summary['avg_volume']
            ))
        db.commit()
    
    @staticmethod
    def create_kmedoids(session_id, summaries):
        """Create K-Medoids cluster summaries."""
        db = get_db()
        for summary in summaries:
            db.execute('''
                INSERT INTO cluster_summary_kmedoids (
                    session_id, cluster_id, retailer_count, percentage,
                    avg_total_volume, sum_total_volume, avg_pesticide_types,
                    avg_packaging_types, avg_volume
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session_id, summary['cluster_id'], summary['retailer_count'], summary['percentage'],
                summary['avg_total_volume'], summary['sum_total_volume'], summary['avg_pesticide_types'],
                summary['avg_packaging_types'], summary['avg_volume']
            ))
        db.commit()
    
    @staticmethod
    def get_hac_by_session(session_id):
        """Get HAC cluster summaries by session ID."""
        db = get_db()
        return db.execute(
            'SELECT * FROM cluster_summary_hac WHERE session_id = ? ORDER BY cluster_id',
            (session_id,)
        ).fetchall()
    
    @staticmethod
    def get_kmedoids_by_session(session_id):
        """Get K-Medoids cluster summaries by session ID."""
        db = get_db()
        return db.execute(
            'SELECT * FROM cluster_summary_kmedoids WHERE session_id = ? ORDER BY cluster_id',
            (session_id,)
        ).fetchall()


class ClusteringResultsModel:
    """Model for clustering results."""
    
    @staticmethod
    def create_batch(session_id, results):
        """Create clustering results in batch."""
        db = get_db()
        for result in results:
            db.execute('''
                INSERT INTO clustering_results (
                    session_id, retailer_id, retailer_name, hac_cluster, kmedoids_cluster,
                    total_volume, num_pesticide_types, num_packaging_types, avg_volume
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session_id, result['retailer_id'], result['retailer_name'],
                result['hac_cluster'], result['kmedoids_cluster'],
                result['total_volume'], result['num_pesticide_types'],
                result['num_packaging_types'], result['avg_volume']
            ))
        db.commit()
    
    @staticmethod
    def get_by_session(session_id):
        """Get clustering results by session ID."""
        db = get_db()
        return db.execute(
            'SELECT * FROM clustering_results WHERE session_id = ? ORDER BY retailer_name',
            (session_id,)
        ).fetchall()
