"""
API routes for the Flask application
"""

import os
import uuid
from flask import Blueprint, request, jsonify, current_app
import pandas as pd
from app.models.database import (
    SessionModel, CleaningStatisticsModel, PreprocessingStatisticsModel,
    ClusteringMetricsModel, ClusterSummaryModel, get_db
)
from app.services.data_cleaning import clean_data
from app.services.preprocessing import preprocess_data
from app.services.clustering import perform_clustering

api_bp = Blueprint('api', __name__)


@api_bp.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.endswith('.xlsx'):
        return jsonify({'error': 'Only Excel files (.xlsx) are allowed'}), 400
    
    try:
        # Generate unique filename
        unique_filename = f"{uuid.uuid4().hex}_{file.filename}"
        file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save file
        file.save(file_path)
        file_size = os.path.getsize(file_path)
        
        # Create session
        session_id = SessionModel.create(unique_filename, file.filename, file_size)
        
        # Read Excel file
        df = pd.read_excel(file_path)
        
        # Perform data cleaning
        cleaning_stats, df_cleaned = clean_data(df, session_id)
        
        # Save cleaning statistics
        CleaningStatisticsModel.create(session_id, cleaning_stats)
        
        # Update session status
        SessionModel.update_status(session_id, 'cleaned')
        
        return jsonify({
            'success': True,
            'message': 'File uploaded and cleaned successfully',
            'session_id': session_id,
            'cleaning_stats': cleaning_stats
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/preprocess/<int:session_id>', methods=['POST'])
def preprocess(session_id):
    """Perform preprocessing on cleaned data."""
    try:
        session = SessionModel.get_by_id(session_id)
        if not session:
            return jsonify({'error': 'Session not found'}), 404
        
        # Perform preprocessing
        preprocessing_stats, df_clustering, df_scaled = preprocess_data(session_id)
        
        # Save preprocessing statistics
        PreprocessingStatisticsModel.create(session_id, preprocessing_stats)
        
        # Update session status
        SessionModel.update_status(session_id, 'preprocessed')
        
        return jsonify({
            'success': True,
            'message': 'Preprocessing completed successfully',
            'preprocessing_stats': preprocessing_stats
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/clustering/<int:session_id>', methods=['POST'])
def clustering(session_id):
    """Perform clustering on preprocessed data."""
    try:
        session = SessionModel.get_by_id(session_id)
        if not session:
            return jsonify({'error': 'Session not found'}), 404
        
        # Get number of clusters from request (default: 3)
        n_clusters = request.json.get('n_clusters', 3) if request.json else 3
        
        # Perform clustering
        clustering_result = perform_clustering(session_id, n_clusters)
        
        if not clustering_result:
            return jsonify({'error': 'No data available for clustering'}), 400
        
        # Save clustering metrics
        ClusteringMetricsModel.create(session_id, clustering_result['metrics'])
        
        # Save cluster summaries
        ClusterSummaryModel.create_hac(session_id, clustering_result['hac_summaries'])
        ClusterSummaryModel.create_kmedoids(session_id, clustering_result['kmedoids_summaries'])
        
        # Update session status
        SessionModel.update_status(session_id, 'completed')
        
        return jsonify({
            'success': True,
            'message': 'Clustering completed successfully',
            'metrics': clustering_result['metrics'],
            'hac_summaries': clustering_result['hac_summaries'],
            'kmedoids_summaries': clustering_result['kmedoids_summaries']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/process-all', methods=['POST'])
def process_all():
    """Upload, clean, preprocess, and cluster data in one step."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.endswith('.xlsx'):
        return jsonify({'error': 'Only Excel files (.xlsx) are allowed'}), 400
    
    try:
        # Generate unique filename
        unique_filename = f"{uuid.uuid4().hex}_{file.filename}"
        file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save file
        file.save(file_path)
        file_size = os.path.getsize(file_path)
        
        # Create session
        session_id = SessionModel.create(unique_filename, file.filename, file_size)
        
        # Step 1: Read and clean data
        df = pd.read_excel(file_path)
        cleaning_stats, df_cleaned = clean_data(df, session_id)
        CleaningStatisticsModel.create(session_id, cleaning_stats)
        SessionModel.update_status(session_id, 'cleaned')
        
        # Step 2: Preprocess data
        preprocessing_stats, df_clustering, df_scaled = preprocess_data(session_id)
        PreprocessingStatisticsModel.create(session_id, preprocessing_stats)
        SessionModel.update_status(session_id, 'preprocessed')
        
        # Step 3: Perform clustering
        n_clusters = 3
        clustering_result = perform_clustering(session_id, n_clusters)
        
        if clustering_result:
            ClusteringMetricsModel.create(session_id, clustering_result['metrics'])
            ClusterSummaryModel.create_hac(session_id, clustering_result['hac_summaries'])
            ClusterSummaryModel.create_kmedoids(session_id, clustering_result['kmedoids_summaries'])
        
        SessionModel.update_status(session_id, 'completed')
        
        return jsonify({
            'success': True,
            'message': 'All processing completed successfully',
            'session_id': session_id,
            'cleaning_stats': cleaning_stats,
            'preprocessing_stats': preprocessing_stats,
            'clustering_metrics': clustering_result['metrics'] if clustering_result else None
        })
    
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


@api_bp.route('/stats', methods=['GET'])
def get_stats():
    """Get overall statistics."""
    try:
        session = SessionModel.get_latest()
        
        if not session:
            return jsonify({
                'has_data': False,
                'message': 'No data available'
            })
        
        cleaning_stats = CleaningStatisticsModel.get_by_session(session['id'])
        preprocessing_stats = PreprocessingStatisticsModel.get_by_session(session['id'])
        clustering_metrics = ClusteringMetricsModel.get_by_session(session['id'])
        
        return jsonify({
            'has_data': True,
            'session_id': session['id'],
            'session_status': session['status'],
            'cleaning_stats': dict(cleaning_stats) if cleaning_stats else None,
            'preprocessing_stats': dict(preprocessing_stats) if preprocessing_stats else None,
            'clustering_metrics': dict(clustering_metrics) if clustering_metrics else None
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/results/<int:session_id>', methods=['GET'])
def get_results(session_id):
    """Get clustering results for a session."""
    try:
        from app.services.clustering import get_clustering_results
        results = get_clustering_results(session_id)
        
        return jsonify({
            'success': True,
            'results': results
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/export/<int:session_id>', methods=['GET'])
def export_results(session_id):
    """Export clustering results to Excel."""
    try:
        from flask import send_file
        import io
        
        # Get data from database
        db = get_db()
        results = db.execute(
            'SELECT * FROM clustering_results WHERE session_id = ?',
            (session_id,)
        ).fetchall()
        
        if not results:
            return jsonify({'error': 'No results found'}), 404
        
        # Create DataFrame
        df = pd.DataFrame([dict(row) for row in results])
        
        # Create Excel file in memory
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Clustering Results', index=False)
        
        output.seek(0)
        
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=f'clustering_results_{session_id}.xlsx'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/export/aggregated/<int:session_id>', methods=['GET'])
def export_aggregated_data(session_id):
    """Export aggregated retailer data to Excel."""
    try:
        from flask import send_file
        import io
        
        db = get_db()
        results = db.execute(
            'SELECT * FROM aggregated_retailer_data WHERE session_id = ?',
            (session_id,)
        ).fetchall()
        
        if not results:
            return jsonify({'error': 'No data found'}), 404
        
        # Create DataFrame with proper column names
        data = []
        for row in results:
            data.append({
                'RETAILER NAME (R1)': row['retailer_name'],
                'NUM_PESTICIDE_TYPES': row['jenis_pestisida'],
                'NUM_PACKAGING_TYPES': row['packaging'],
                'TOTAL VOLUME (L/KG)': row['total_volume'],
            })
        
        df = pd.DataFrame(data)
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Retailer Aggregated Data', index=False)
        
        output.seek(0)
        
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=f'retailer_aggregated_data_{session_id}.xlsx'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/export/clustering-original/<int:session_id>', methods=['GET'])
def export_clustering_original(session_id):
    """Export clustering data original (before scaling) to Excel."""
    try:
        from flask import send_file
        import io
        
        db = get_db()
        results = db.execute(
            'SELECT * FROM aggregated_retailer_data WHERE session_id = ?',
            (session_id,)
        ).fetchall()
        
        if not results:
            return jsonify({'error': 'No data found'}), 404
        
        # Create DataFrame with proper column names
        data = []
        for idx, row in enumerate(results, 1):
            data.append({
                'RETAILER NAME (R1)': row['retailer_name'],
                'TOTAL VOLUME (L/KG)': row['total_volume'],
                'NUM_PESTICIDE_TYPES': row['num_pesticide_types'],
                'NUM_PACKAGING_TYPES': row['num_packaging_types'],
                'AVG_VOLUME': row['avg_volume']
            })
        
        df = pd.DataFrame(data)
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Clustering Data Original', index=False)
        
        output.seek(0)
        
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=f'clustering_data_original_{session_id}.xlsx'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/export/preprocessing-metadata/<int:session_id>', methods=['GET'])
def export_preprocessing_metadata(session_id):
    """Export preprocessing metadata to Excel."""
    try:
        from flask import send_file
        import io
        
        stats = PreprocessingStatisticsModel.get_by_session(session_id)
        
        if not stats:
            return jsonify({'error': 'No data found'}), 404
        
        # Create DataFrame with feature statistics
        data = [
            {
                'Feature': 'TOTAL VOLUME (L/KG)',
                'Original_Min': stats['total_volume_min'],
                'Original_Max': stats['total_volume_max'],
                'Original_Mean': stats['total_volume_mean'],
                'Original_Std': stats['total_volume_std'],
                'Scaler_Mean': stats['scaler_mean_total_volume'],
                'Scaler_Scale': stats['scaler_scale_total_volume']
            },
            {
                'Feature': 'NUM_PESTICIDE_TYPES',
                'Original_Min': stats['num_pesticide_min'],
                'Original_Max': stats['num_pesticide_max'],
                'Original_Mean': stats['num_pesticide_mean'],
                'Original_Std': stats['num_pesticide_std'],
                'Scaler_Mean': stats['scaler_mean_num_pesticide'],
                'Scaler_Scale': stats['scaler_scale_num_pesticide']
            },
            {
                'Feature': 'NUM_PACKAGING_TYPES',
                'Original_Min': stats['num_packaging_min'],
                'Original_Max': stats['num_packaging_max'],
                'Original_Mean': stats['num_packaging_mean'],
                'Original_Std': stats['num_packaging_std'],
                'Scaler_Mean': stats['scaler_mean_num_packaging'],
                'Scaler_Scale': stats['scaler_scale_num_packaging']
            },
            {
                'Feature': 'AVG_VOLUME',
                'Original_Min': stats['avg_volume_min'],
                'Original_Max': stats['avg_volume_max'],
                'Original_Mean': stats['avg_volume_mean'],
                'Original_Std': stats['avg_volume_std'],
                'Scaler_Mean': stats['scaler_mean_avg_volume'],
                'Scaler_Scale': stats['scaler_scale_avg_volume']
            }
        ]
        
        df = pd.DataFrame(data)
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Preprocessing Metadata', index=False)
        
        output.seek(0)
        
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=f'preprocessing_metadata_{session_id}.xlsx'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/export/clustering-scaled/<int:session_id>', methods=['GET'])
def export_clustering_scaled(session_id):
    """Export clustering data scaled to Excel."""
    try:
        from flask import send_file
        import io
        
        db = get_db()
        results = db.execute(
            'SELECT * FROM scaled_features WHERE session_id = ?',
            (session_id,)
        ).fetchall()
        
        if not results:
            return jsonify({'error': 'No data found'}), 404
        
        # Create DataFrame with proper column names
        data = []
        for idx, row in enumerate(results, 1):
            data.append({
                'RETAILER NAME (R1)': row['retailer_name'],
                'TOTAL VOLUME (L/KG)': round(row['total_volume_scaled'], 3),
                'NUM_PESTICIDE_TYPES': round(row['num_pesticide_types_scaled'], 3),
                'NUM_PACKAGING_TYPES': round(row['num_packaging_types_scaled'], 3),
                'AVG_VOLUME': round(row['avg_volume_scaled'], 3)
            })
        df = pd.DataFrame(data)
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Clustering Data Scaled', index=False)
        
        output.seek(0)
        
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=f'clustering_data_scaled_{session_id}.xlsx'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/dendrogram/<int:session_id>', methods=['GET'])
def get_dendrogram(session_id):
    """Generate and return dendrogram image."""
    try:
        from flask import make_response
        from app.services.clustering import generate_dendrogram
        
        # Generate dendrogram
        img_buffer = generate_dendrogram(session_id)
        
        if img_buffer is None:
            return jsonify({'error': 'No data found for dendrogram'}), 404
        
        # Create response with image data
        response = make_response(img_buffer.getvalue())
        response.headers['Content-Type'] = 'image/png'
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/dendrogram/<int:session_id>/download', methods=['GET'])
def download_dendrogram(session_id):
    """Download dendrogram as PNG file."""
    try:
        from flask import send_file
        from app.services.clustering import generate_dendrogram
        import io
        
        # Generate dendrogram
        img_buffer = generate_dendrogram(session_id)
        
        if img_buffer is None:
            return jsonify({'error': 'No data found for dendrogram'}), 404
        
        # Create fresh buffer for download
        download_buffer = io.BytesIO(img_buffer.getvalue())
        
        return send_file(
            download_buffer,
            mimetype='image/png',
            as_attachment=True,
            download_name=f'dendrogram_hac_{session_id}.png'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/reset', methods=['POST'])
def reset_all_data():
    """Reset all data and start fresh."""
    try:
        import shutil
        
        db = get_db()
        
        # Delete all data from all tables
        tables = [
            'clustering_results',
            'cluster_summary_kmedoids',
            'cluster_summary_hac',
            'clustering_metrics',
            'scaled_features',
            'aggregated_retailer_data',
            'preprocessing_statistics',
            'cleaned_data',
            'cleaning_statistics',
            'upload_sessions'
        ]
        
        for table in tables:
            try:
                db.execute(f'DELETE FROM {table}')
            except Exception:
                pass  # Table might not exist
        
        db.commit()
        
        # Clear uploads folder
        upload_folder = current_app.config['UPLOAD_FOLDER']
        if os.path.exists(upload_folder):
            for filename in os.listdir(upload_folder):
                file_path = os.path.join(upload_folder, filename)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                except Exception:
                    pass
        
        return jsonify({
            'success': True,
            'message': 'All data has been reset successfully'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/scatter/<int:session_id>/<algorithm>', methods=['GET'])
def get_scatter_plot(session_id, algorithm):
    """Generate and return scatter plot image."""
    try:
        from flask import make_response
        from app.services.clustering import generate_scatter_plot
        
        if algorithm not in ['hac', 'kmedoids']:
            return jsonify({'error': 'Invalid algorithm. Use "hac" or "kmedoids"'}), 400
        
        img_buffer = generate_scatter_plot(session_id, algorithm)
        
        if img_buffer is None:
            return jsonify({'error': 'No data found for scatter plot'}), 404
        
        # Create response with image data
        response = make_response(img_buffer.getvalue())
        response.headers['Content-Type'] = 'image/png'
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/scatter/<int:session_id>/<algorithm>/download', methods=['GET'])
def download_scatter_plot(session_id, algorithm):
    """Download scatter plot as PNG file."""
    try:
        from flask import send_file
        from app.services.clustering import generate_scatter_plot
        import io
        
        if algorithm not in ['hac', 'kmedoids']:
            return jsonify({'error': 'Invalid algorithm. Use "hac" or "kmedoids"'}), 400
        
        img_buffer = generate_scatter_plot(session_id, algorithm)
        
        if img_buffer is None:
            return jsonify({'error': 'No data found for scatter plot'}), 404
        
        # Create fresh buffer for download
        download_buffer = io.BytesIO(img_buffer.getvalue())
        
        return send_file(
            download_buffer,
            mimetype='image/png',
            as_attachment=True,
            download_name=f'scatter_plot_{algorithm}_{session_id}.png'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/metrics-chart/<int:session_id>', methods=['GET'])
def get_metrics_chart(session_id):
    """Generate and return metrics comparison chart."""
    try:
        from flask import make_response
        from app.services.clustering import generate_metrics_chart
        
        img_buffer = generate_metrics_chart(session_id)
        
        if img_buffer is None:
            return jsonify({'error': 'No data found for metrics chart'}), 404
        
        # Create response with image data
        response = make_response(img_buffer.getvalue())
        response.headers['Content-Type'] = 'image/png'
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/metrics-chart/<int:session_id>/download', methods=['GET'])
def download_metrics_chart(session_id):
    """Download metrics chart as PNG file."""
    try:
        from flask import send_file
        from app.services.clustering import generate_metrics_chart
        import io
        
        img_buffer = generate_metrics_chart(session_id)
        
        if img_buffer is None:
            return jsonify({'error': 'No data found for metrics chart'}), 404
        
        # Create fresh buffer for download
        download_buffer = io.BytesIO(img_buffer.getvalue())
        
        return send_file(
            download_buffer,
            mimetype='image/png',
            as_attachment=True,
            download_name=f'metrics_comparison_{session_id}.png'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/distribution-chart/<int:session_id>', methods=['GET'])
def get_distribution_chart(session_id):
    """Generate and return cluster distribution chart."""
    try:
        from flask import make_response
        from app.services.clustering import generate_cluster_distribution_chart
        
        img_buffer = generate_cluster_distribution_chart(session_id)
        
        if img_buffer is None:
            return jsonify({'error': 'No data found for distribution chart'}), 404
        
        # Create response with image data
        response = make_response(img_buffer.getvalue())
        response.headers['Content-Type'] = 'image/png'
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/distribution-chart/<int:session_id>/download', methods=['GET'])
def download_distribution_chart(session_id):
    """Download distribution chart as PNG file."""
    try:
        from flask import send_file
        from app.services.clustering import generate_cluster_distribution_chart
        import io
        
        img_buffer = generate_cluster_distribution_chart(session_id)
        
        if img_buffer is None:
            return jsonify({'error': 'No data found for distribution chart'}), 404
        
        # Create fresh buffer for download
        download_buffer = io.BytesIO(img_buffer.getvalue())
        
        return send_file(
            download_buffer,
            mimetype='image/png',
            as_attachment=True,
            download_name=f'cluster_distribution_{session_id}.png'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

