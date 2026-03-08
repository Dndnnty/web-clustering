"""
Main routes for the Flask application
"""

from flask import Blueprint, render_template, redirect, url_for, flash, request, current_app
from app.models.database import (
    SessionModel, CleaningStatisticsModel, PreprocessingStatisticsModel,
    ClusteringMetricsModel, ClusterSummaryModel, ClusteringResultsModel, get_db
)

main_bp = Blueprint('main', __name__)


@main_bp.route('/')
def dashboard():
    """Dashboard page - main landing page."""
    # Get latest session
    session = SessionModel.get_latest()
    
    # Get statistics if session exists
    stats = {
        'total_data': 0,
        'unique_retailers': 0,
        'processed_clusters': 0,
        'last_update': None
    }
    
    if session:
        cleaning_stats = CleaningStatisticsModel.get_by_session(session['id'])
        if cleaning_stats:
            stats['total_data'] = cleaning_stats['final_rows']
            stats['unique_retailers'] = cleaning_stats['unique_retailers']
        
        clustering_metrics = ClusteringMetricsModel.get_by_session(session['id'])
        if clustering_metrics:
            stats['processed_clusters'] = clustering_metrics['hac_num_clusters']
        
        stats['last_update'] = session['updated_at']
        stats['session_status'] = session['status']
    
    return render_template('dashboard.html', stats=stats, session=session)


@main_bp.route('/upload')
def upload():
    """Upload data page."""
    return render_template('upload.html')


@main_bp.route('/cleaning')
def cleaning_results():
    """Data cleaning results page."""
    session = SessionModel.get_latest()
    
    if not session:
        flash('Belum ada data yang diupload. Silakan upload data terlebih dahulu.', 'warning')
        return redirect(url_for('main.upload'))
    
    cleaning_stats = CleaningStatisticsModel.get_by_session(session['id'])
    
    if not cleaning_stats:
        flash('Data belum diproses. Silakan upload data terlebih dahulu.', 'warning')
        return redirect(url_for('main.upload'))
    
    # Get sample of cleaned data
    from app.services.data_cleaning import get_cleaned_data_sample
    sample_data = get_cleaned_data_sample(session['id'], limit=10)
    
    return render_template('cleaning.html', 
                         stats=dict(cleaning_stats), 
                         sample_data=sample_data,
                         session=dict(session))


@main_bp.route('/preprocessing')
def preprocessing_results():
    """Preprocessing results page."""
    session = SessionModel.get_latest()
    
    if not session:
        flash('Belum ada data yang diupload. Silakan upload data terlebih dahulu.', 'warning')
        return redirect(url_for('main.upload'))
    
    preprocessing_stats = PreprocessingStatisticsModel.get_by_session(session['id'])
    
    if not preprocessing_stats:
        flash('Data belum dipreprocessing. Silakan lakukan preprocessing terlebih dahulu.', 'warning')
        return redirect(url_for('main.cleaning_results'))
    
    # Get sample of aggregated data
    from app.services.preprocessing import get_aggregated_data_sample
    sample_data = get_aggregated_data_sample(session['id'], limit=10)
    
    return render_template('preprocessing.html', 
                         stats=dict(preprocessing_stats), 
                         sample_data=sample_data,
                         session=dict(session),
                         session_id=session['id'])


@main_bp.route('/clustering')
def clustering_results():
    """Clustering results page."""
    session = SessionModel.get_latest()
    
    if not session:
        flash('Belum ada data yang diupload. Silakan upload data terlebih dahulu.', 'warning')
        return redirect(url_for('main.upload'))
    
    clustering_metrics = ClusteringMetricsModel.get_by_session(session['id'])
    
    if not clustering_metrics:
        flash('Clustering belum dilakukan. Silakan lakukan clustering terlebih dahulu.', 'warning')
        return redirect(url_for('main.preprocessing_results'))
    
    # Get cluster summaries
    hac_summaries = ClusterSummaryModel.get_hac_by_session(session['id'])
    kmedoids_summaries = ClusterSummaryModel.get_kmedoids_by_session(session['id'])
    
    # Get clustering results
    results = ClusteringResultsModel.get_by_session(session['id'])
    
    # Calculate totals
    total_retailers = sum([s['retailer_count'] for s in hac_summaries]) if hac_summaries else 0
    
    return render_template('clustering.html',
                         metrics=dict(clustering_metrics),
                         hac_summaries=[dict(s) for s in hac_summaries],
                         kmedoids_summaries=[dict(s) for s in kmedoids_summaries],
                         results=[dict(r) for r in results[:20]],  # Limit to 20 for display
                         total_retailers=total_retailers,
                         session=dict(session))


@main_bp.route('/documentation')
def documentation():
    """Documentation page with dendrogram."""
    session = SessionModel.get_latest()
    
    if not session:
        return render_template('documentation.html', has_data=False)
    
    clustering_metrics = ClusteringMetricsModel.get_by_session(session['id'])
    
    if not clustering_metrics:
        return render_template('documentation.html', has_data=False)
    
    # Get cluster color info
    from app.services.clustering import get_cluster_color_info
    cluster_colors = get_cluster_color_info()
    
    # Get cluster summaries for recommendations
    hac_summaries = ClusterSummaryModel.get_hac_by_session(session['id'])
    kmedoids_summaries = ClusterSummaryModel.get_kmedoids_by_session(session['id'])
    
    return render_template('documentation.html',
                         has_data=True,
                         session_id=session['id'],
                         session=dict(session),
                         metrics=dict(clustering_metrics),
                         cluster_colors=cluster_colors,
                         hac_summaries=[dict(s) for s in hac_summaries] if hac_summaries else [],
                         kmedoids_summaries=[dict(s) for s in kmedoids_summaries] if kmedoids_summaries else [])


@main_bp.route('/reset')
def reset_data():
    """Reset data page."""
    session = SessionModel.get_latest()
    
    return render_template('reset.html',
                         session=dict(session) if session else None)
