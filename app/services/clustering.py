"""
Clustering Service
Handles HAC and K-Medoids clustering algorithms
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from app.models.database import get_db


def kmedoids(X, n_clusters, max_iter=100, random_state=42):
    """
    K-Medoids implementation using PAM (Partitioning Around Medoids) algorithm
    with Euclidean distance metric.
    
    Args:
        X: numpy array of features
        n_clusters: number of clusters
        max_iter: maximum iterations
        random_state: random seed
        
    Returns:
        tuple: (labels, medoids)
    """
    np.random.seed(random_state)
    n_samples = X.shape[0]
    
    # Initialize medoids randomly
    medoids_idx = np.random.choice(n_samples, n_clusters, replace=False)
    medoids = X[medoids_idx].copy()
    
    for iteration in range(max_iter):
        # Assign each point to nearest medoid using Euclidean distance
        distances = np.zeros((n_samples, n_clusters))
        for i in range(n_clusters):
            distances[:, i] = np.sum((X - medoids[i])**2, axis=1)
        
        labels = np.argmin(distances, axis=1)
        
        # Update medoids using PAM approach
        new_medoids = np.zeros_like(medoids)
        for i in range(n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                # Find medoid: point with minimum total Euclidean distance to other points
                total_distances = np.zeros(len(cluster_points))
                for j, point in enumerate(cluster_points):
                    total_distances[j] = np.sum(np.sqrt(np.sum((cluster_points - point)**2, axis=1)))
                best_idx = np.argmin(total_distances)
                new_medoids[i] = cluster_points[best_idx]
        
        # Check convergence
        if np.allclose(medoids, new_medoids):
            break
        medoids = new_medoids.copy()
    
    return labels, medoids


def perform_clustering(session_id, n_clusters=3):
    """
    Perform both HAC and K-Medoids clustering.
    
    Args:
        session_id: The session ID
        n_clusters: Number of clusters (default: 3)
        
    Returns:
        dict: Clustering results and metrics
    """
    # Get scaled features from database
    db = get_db()
    rows = db.execute(
        '''SELECT sf.*, ard.total_volume as original_total_volume, 
           ard.num_pesticide_types as original_num_pesticide,
           ard.num_packaging_types as original_num_packaging,
           ard.avg_volume as original_avg_volume
           FROM scaled_features sf
           JOIN aggregated_retailer_data ard ON sf.retailer_id = ard.id
           WHERE sf.session_id = ?''',
        (session_id,)
    ).fetchall()
    
    if not rows:
        return None
    
    # Convert to DataFrame
    df_scaled = pd.DataFrame([dict(row) for row in rows])
    
    # Prepare features for clustering
    feature_cols = ['total_volume_scaled', 'num_pesticide_types_scaled', 
                    'num_packaging_types_scaled', 'avg_volume_scaled']
    X = df_scaled[feature_cols].values
    
    retailer_names = df_scaled['retailer_name'].values
    retailer_ids = df_scaled['retailer_id'].values
    
    # === HAC Clustering ===
    hac = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    hac_labels = hac.fit_predict(X)
    hac_silhouette = silhouette_score(X, hac_labels)
    hac_dbi = davies_bouldin_score(X, hac_labels)
    
    # === K-Medoids Clustering ===
    kmedoids_labels, _ = kmedoids(X, n_clusters)
    kmedoids_silhouette = silhouette_score(X, kmedoids_labels)
    kmedoids_dbi = davies_bouldin_score(X, kmedoids_labels)
    
    # Prepare metrics
    metrics = {
        'hac_num_clusters': n_clusters,
        'hac_silhouette_score': float(hac_silhouette),
        'hac_davies_bouldin_index': float(hac_dbi),
        'hac_linkage_method': 'ward',
        'hac_distance_metric': 'euclidean',
        'kmedoids_num_clusters': n_clusters,
        'kmedoids_silhouette_score': float(kmedoids_silhouette),
        'kmedoids_davies_bouldin_index': float(kmedoids_dbi),
        'kmedoids_method': 'PAM',
        'kmedoids_distance_metric': 'euclidean'
    }
    
    # Prepare results for each retailer
    results = []
    for i in range(len(retailer_names)):
        results.append({
            'retailer_id': int(retailer_ids[i]),
            'retailer_name': retailer_names[i],
            'hac_cluster': int(hac_labels[i]),
            'kmedoids_cluster': int(kmedoids_labels[i]),
            'total_volume': float(df_scaled.iloc[i]['original_total_volume']),
            'num_pesticide_types': int(df_scaled.iloc[i]['original_num_pesticide']),
            'num_packaging_types': int(df_scaled.iloc[i]['original_num_packaging']),
            'avg_volume': float(df_scaled.iloc[i]['original_avg_volume'])
        })
    
    # Calculate cluster summaries for HAC
    hac_summaries = calculate_cluster_summaries(results, 'hac_cluster', n_clusters)
    
    # Calculate cluster summaries for K-Medoids
    kmedoids_summaries = calculate_cluster_summaries(results, 'kmedoids_cluster', n_clusters)
    
    # Save results to database
    save_clustering_results_to_db(session_id, results)
    
    return {
        'metrics': metrics,
        'results': results,
        'hac_summaries': hac_summaries,
        'kmedoids_summaries': kmedoids_summaries
    }


def calculate_cluster_summaries(results, cluster_key, n_clusters):
    """Calculate summary statistics for each cluster."""
    df = pd.DataFrame(results)
    summaries = []
    
    total_retailers = len(df)
    
    for cluster_id in range(n_clusters):
        cluster_data = df[df[cluster_key] == cluster_id]
        
        if len(cluster_data) > 0:
            summary = {
                'cluster_id': int(cluster_id),
                'retailer_count': int(len(cluster_data)),
                'percentage': float(round(100 * len(cluster_data) / total_retailers, 2)),
                'avg_total_volume': float(round(cluster_data['total_volume'].mean(), 2)),
                'sum_total_volume': float(round(cluster_data['total_volume'].sum(), 2)),
                'avg_pesticide_types': float(round(cluster_data['num_pesticide_types'].mean(), 2)),
                'avg_packaging_types': float(round(cluster_data['num_packaging_types'].mean(), 2)),
                'avg_volume': float(round(cluster_data['avg_volume'].mean(), 2))
            }
        else:
            summary = {
                'cluster_id': int(cluster_id),
                'retailer_count': 0,
                'percentage': 0.0,
                'avg_total_volume': 0.0,
                'sum_total_volume': 0.0,
                'avg_pesticide_types': 0.0,
                'avg_packaging_types': 0.0,
                'avg_volume': 0.0
            }
        
        summaries.append(summary)
    
    return summaries


def save_clustering_results_to_db(session_id, results):
    """Save clustering results to database."""
    db = get_db()
    
    # Clear existing results for this session
    db.execute('DELETE FROM clustering_results WHERE session_id = ?', (session_id,))
    
    for result in results:
        db.execute('''
            INSERT INTO clustering_results (
                session_id, retailer_id, retailer_name, hac_cluster, kmedoids_cluster,
                total_volume, num_pesticide_types, num_packaging_types, avg_volume
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id,
            result['retailer_id'],
            result['retailer_name'],
            result['hac_cluster'],
            result['kmedoids_cluster'],
            result['total_volume'],
            result['num_pesticide_types'],
            result['num_packaging_types'],
            result['avg_volume']
        ))
    
    db.commit()


def get_clustering_results(session_id):
    """Get clustering results from database."""
    db = get_db()
    rows = db.execute(
        'SELECT * FROM clustering_results WHERE session_id = ? ORDER BY retailer_name',
        (session_id,)
    ).fetchall()
    
    return [dict(row) for row in rows]


def generate_dendrogram(session_id, n_clusters=3):
    """
    Generate dendrogram image for HAC clustering.
    
    Args:
        session_id: The session ID
        n_clusters: Number of clusters for cut-off line
        
    Returns:
        BytesIO: Image buffer containing the dendrogram
    """
    import io
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram, linkage, fcluster, set_link_color_palette
    
    # Get scaled features from database
    db = get_db()
    rows = db.execute(
        'SELECT * FROM scaled_features WHERE session_id = ?',
        (session_id,)
    ).fetchall()
    
    if not rows:
        return None
    
    # Convert to DataFrame
    df_scaled = pd.DataFrame([dict(row) for row in rows])
    
    # Prepare features for clustering
    feature_cols = ['total_volume_scaled', 'num_pesticide_types_scaled', 
                    'num_packaging_types_scaled', 'avg_volume_scaled']
    X = df_scaled[feature_cols].values
    retailer_names = df_scaled['retailer_name'].values
    
    # Create linkage matrix using Ward method
    Z = linkage(X, method='ward', metric='euclidean')
    
    # Create figure with custom styling
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Set background color
    fig.patch.set_facecolor('#f7f8f6')
    ax.set_facecolor('#f7f8f6')
    
    # Set custom color palette for dendrogram
    set_link_color_palette(['#3b82f6', '#f59e0b', '#48a211'])  # Blue, Orange, Green
    
    # Generate dendrogram
    dendro = dendrogram(
        Z,
        labels=retailer_names,
        leaf_rotation=90,
        leaf_font_size=8,
        ax=ax,
        color_threshold=Z[-(n_clusters-1), 2],  # Color threshold for n clusters
        above_threshold_color='#94a3b8'
    )
    
    # Reset color palette to default
    set_link_color_palette(None)

    # Add cut-off line
    cut_off_height = Z[-(n_clusters-1), 2]
    ax.axhline(y=cut_off_height, color='#ef4444', linestyle='--', linewidth=2, 
               label=f'Cut-off untuk {n_clusters} cluster (h={cut_off_height:.2f})')
    
    # Styling
    ax.set_title('Dendrogram HAC (Ward Linkage)', fontsize=16, fontweight='bold', 
                 color='#1e293b', pad=20)
    ax.set_xlabel('Retailer', fontsize=12, color='#475569', labelpad=10)
    ax.set_ylabel('Jarak (Euclidean)', fontsize=12, color='#475569', labelpad=10)
    
    # Add legend
    ax.legend(loc='upper right', fontsize=10)
    
    # Add grid
    ax.yaxis.grid(True, linestyle='--', alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save to buffer
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight', 
                facecolor='#f7f8f6', edgecolor='none')
    buffer.seek(0)
    plt.close(fig)
    
    return buffer

# Define consistent cluster colors
CLUSTER_COLORS = ['#48a211', '#3b82f6', '#f59e0b']  # Green, Blue, Orange
CLUSTER_NAMES = ['Cluster 0', 'Cluster 1', 'Cluster 2']

def generate_scatter_plot(session_id, algorithm='hac'):
    """
    Generate scatter plot for clustering results.
    
    Args:
        session_id: The session ID
        algorithm: 'hac' or 'kmedoids'
        
    Returns:
        BytesIO: Image buffer containing the scatter plot
    """
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    
    # Get data from database
    db = get_db()
    
    # Get scaled features
    scaled_rows = db.execute(
        'SELECT * FROM scaled_features WHERE session_id = ?',
        (session_id,)
    ).fetchall()
    
    # Get clustering results
    cluster_rows = db.execute(
        'SELECT * FROM clustering_results WHERE session_id = ?',
        (session_id,)
    ).fetchall()
    
    if not scaled_rows or not cluster_rows:
        return None
    
    df_scaled = pd.DataFrame([dict(row) for row in scaled_rows])
    df_clusters = pd.DataFrame([dict(row) for row in cluster_rows])
    
    # Prepare features
    feature_cols = ['total_volume_scaled', 'num_pesticide_types_scaled', 
                    'num_packaging_types_scaled', 'avg_volume_scaled']
    X = df_scaled[feature_cols].values
    
    # Get cluster labels
    cluster_col = 'hac_cluster' if algorithm == 'hac' else 'kmedoids_cluster'
    labels = df_clusters[cluster_col].values
    
    # Apply PCA to reduce to 2D for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor('#f7f8f6')
    ax.set_facecolor('#f7f8f6')
    
    # Plot each cluster
    for cluster_id in range(3):
        mask = labels == cluster_id
        ax.scatter(
            X_pca[mask, 0], 
            X_pca[mask, 1],
            c=CLUSTER_COLORS[cluster_id],
            label=f'Cluster {cluster_id} ({mask.sum()} retailer)',
            s=100,
            alpha=0.7,
            edgecolors='white',
            linewidth=1.5
        )
    
    # Styling
    algo_name = 'HAC (Ward)' if algorithm == 'hac' else 'K-Medoids (PAM)'
    ax.set_title(f'Scatter Plot Clustering {algo_name}', fontsize=16, fontweight='bold', 
                 color='#1e293b', pad=20)
    ax.set_xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', 
                  fontsize=12, color='#475569', labelpad=10)
    ax.set_ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', 
                  fontsize=12, color='#475569', labelpad=10)
    
    # Legend
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    
    # Grid
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save to buffer
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight', 
                facecolor='#f7f8f6', edgecolor='none')
    buffer.seek(0)
    plt.close(fig)
    
    return buffer


def generate_metrics_chart(session_id):
    """
    Generate bar chart comparing HAC and K-Medoids metrics.
    
    Args:
        session_id: The session ID
        
    Returns:
        BytesIO: Image buffer containing the metrics comparison chart
    """
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    # Get metrics from database
    db = get_db()
    metrics_row = db.execute(
        'SELECT * FROM clustering_metrics WHERE session_id = ?',
        (session_id,)
    ).fetchone()
    
    if not metrics_row:
        return None
    
    metrics = dict(metrics_row)
    
    # Create figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor('#f7f8f6')
    
    algorithms = ['HAC\n(Ward)', 'K-Medoids\n(PAM)']
    bar_colors = ['#48a211', '#3b82f6']
    
    # === Silhouette Score Chart ===
    ax1 = axes[0]
    ax1.set_facecolor('#f7f8f6')
    
    silhouette_scores = [
        metrics['hac_silhouette_score'],
        metrics['kmedoids_silhouette_score']
    ]
    
    bars1 = ax1.bar(algorithms, silhouette_scores, color=bar_colors, width=0.5, 
                    edgecolor='white', linewidth=2)
    
    # Add value labels on bars
    for bar, val in zip(bars1, silhouette_scores):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                 f'{val:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Highlight better score
    best_idx = 0 if silhouette_scores[0] > silhouette_scores[1] else 1
    bars1[best_idx].set_edgecolor('#fbbf24')
    bars1[best_idx].set_linewidth(4)
    
    ax1.set_title('Silhouette Score\n(Semakin tinggi semakin baik)', fontsize=14, 
                  fontweight='bold', color='#1e293b', pad=15)
    ax1.set_ylabel('Score', fontsize=12, color='#475569')
    ax1.set_ylim(0, max(silhouette_scores) * 1.2)
    ax1.yaxis.grid(True, linestyle='--', alpha=0.3)
    
    # Add annotation for better algorithm
    ax1.annotate('✓ Lebih Baik', xy=(best_idx, silhouette_scores[best_idx]), 
                 xytext=(best_idx, silhouette_scores[best_idx] * 1.15),
                 ha='center', fontsize=10, color='#16a34a', fontweight='bold')
    
    # === Davies-Bouldin Index Chart ===
    ax2 = axes[1]
    ax2.set_facecolor('#f7f8f6')
    
    dbi_scores = [
        metrics['hac_davies_bouldin_index'],
        metrics['kmedoids_davies_bouldin_index']
    ]
    
    bars2 = ax2.bar(algorithms, dbi_scores, color=bar_colors, width=0.5,
                    edgecolor='white', linewidth=2)
    
    # Add value labels on bars
    for bar, val in zip(bars2, dbi_scores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                 f'{val:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Highlight better score (lower is better for DBI)
    best_idx = 0 if dbi_scores[0] < dbi_scores[1] else 1
    bars2[best_idx].set_edgecolor('#fbbf24')
    bars2[best_idx].set_linewidth(4)
    
    ax2.set_title('Davies-Bouldin Index\n(Semakin rendah semakin baik)', fontsize=14, 
                  fontweight='bold', color='#1e293b', pad=15)
    ax2.set_ylabel('Index', fontsize=12, color='#475569')
    ax2.set_ylim(0, max(dbi_scores) * 1.3)
    ax2.yaxis.grid(True, linestyle='--', alpha=0.3)
    
    # Add annotation for better algorithm
    ax2.annotate('✓ Lebih Baik', xy=(best_idx, dbi_scores[best_idx]), 
                 xytext=(best_idx, dbi_scores[best_idx] + max(dbi_scores) * 0.15),
                 ha='center', fontsize=10, color='#16a34a', fontweight='bold')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save to buffer
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight', 
                facecolor='#f7f8f6', edgecolor='none')
    buffer.seek(0)
    plt.close(fig)
    
    return buffer


def generate_cluster_distribution_chart(session_id):
    """
    Generate pie/donut chart showing cluster distribution for both algorithms.
    
    Args:
        session_id: The session ID
        
    Returns:
        BytesIO: Image buffer containing the distribution chart
    """
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    # Get cluster summaries from database
    db = get_db()
    
    hac_rows = db.execute(
        'SELECT * FROM cluster_summary_hac WHERE session_id = ? ORDER BY cluster_id',
        (session_id,)
    ).fetchall()
    
    kmedoids_rows = db.execute(
        'SELECT * FROM cluster_summary_kmedoids WHERE session_id = ? ORDER BY cluster_id',
        (session_id,)
    ).fetchall()
    
    if not hac_rows or not kmedoids_rows:
        return None
    
    # Create figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.patch.set_facecolor('#f7f8f6')
    
    # === HAC Distribution ===
    ax1 = axes[0]
    ax1.set_facecolor('#f7f8f6')
    
    hac_counts = [row['retailer_count'] for row in hac_rows]
    hac_labels = [f"Cluster {row['cluster_id']}\n({row['retailer_count']} retailer)" for row in hac_rows]
    
    wedges1, texts1, autotexts1 = ax1.pie(
        hac_counts, 
        labels=hac_labels,
        colors=CLUSTER_COLORS,
        autopct='%1.1f%%',
        startangle=90,
        explode=(0.02, 0.02, 0.02),
        shadow=True,
        textprops={'fontsize': 10}
    )
    
    for autotext in autotexts1:
        autotext.set_fontweight('bold')
        autotext.set_color('white')
    
    ax1.set_title('Distribusi Cluster HAC (Ward)', fontsize=14, fontweight='bold', 
                  color='#1e293b', pad=20)
    
    # === K-Medoids Distribution ===
    ax2 = axes[1]
    ax2.set_facecolor('#f7f8f6')
    
    kmedoids_counts = [row['retailer_count'] for row in kmedoids_rows]
    kmedoids_labels = [f"Cluster {row['cluster_id']}\n({row['retailer_count']} retailer)" for row in kmedoids_rows]
    
    wedges2, texts2, autotexts2 = ax2.pie(
        kmedoids_counts, 
        labels=kmedoids_labels,
        colors=CLUSTER_COLORS,
        autopct='%1.1f%%',
        startangle=90,
        explode=(0.02, 0.02, 0.02),
        shadow=True,
        textprops={'fontsize': 10}
    )
    
    for autotext in autotexts2:
        autotext.set_fontweight('bold')
        autotext.set_color('white')
    
    ax2.set_title('Distribusi Cluster K-Medoids (PAM)', fontsize=14, fontweight='bold', 
                  color='#1e293b', pad=20)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save to buffer
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight', 
                facecolor='#f7f8f6', edgecolor='none')
    buffer.seek(0)
    plt.close(fig)
    
    return buffer


def get_cluster_color_info():
    """Return cluster color information for display."""
    return [
        {'cluster_id': 0, 'color': CLUSTER_COLORS[0], 'color_name': 'Hijau (Green)'},
        {'cluster_id': 1, 'color': CLUSTER_COLORS[1], 'color_name': 'Biru (Blue)'},
        {'cluster_id': 2, 'color': CLUSTER_COLORS[2], 'color_name': 'Oranye (Orange)'}
    ]
