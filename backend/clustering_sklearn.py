import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import numpy as np
import os

def run():
    """Generate clustering analysis"""
    try:
        # Load data
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(script_dir, "dataset.csv")
        df = pd.read_csv(dataset_path)
        
        # Select features for clustering
        feature_cols = ["Open", "Close", "Volume"]
        # Add additional features if available
        optional_features = ["Volatility", "MA_5", "MA_10"]
        for feat in optional_features:
            if feat in df.columns:
                feature_cols.append(feat)
        
        X = df[feature_cols].dropna()
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # K-means clustering
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(X_scaled)
        
        # DBSCAN clustering
        dbscan = DBSCAN(eps=0.5, min_samples=5)
        dbscan_labels = dbscan.fit_predict(X_scaled)
        
        # Calculate silhouette scores
        if len(np.unique(kmeans_labels)) > 1:
            kmeans_silhouette = silhouette_score(X_scaled, kmeans_labels)
        else:
            kmeans_silhouette = 0
            
        if len(np.unique(dbscan_labels)) > 1:
            dbscan_silhouette = silhouette_score(X_scaled, dbscan_labels)
        else:
            dbscan_silhouette = 0
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # K-means clustering (Open vs Close)
        scatter1 = axes[0,0].scatter(X["Open"], X["Close"], c=kmeans_labels, 
                                   cmap='viridis', alpha=0.6)
        axes[0,0].set_xlabel("Open Price")
        axes[0,0].set_ylabel("Close Price")
        axes[0,0].set_title(f"K-Means Clustering\nSilhouette Score: {kmeans_silhouette:.3f}")
        plt.colorbar(scatter1, ax=axes[0,0])
        
        # DBSCAN clustering (Open vs Close)
        scatter2 = axes[0,1].scatter(X["Open"], X["Close"], c=dbscan_labels, 
                                   cmap='viridis', alpha=0.6)
        axes[0,1].set_xlabel("Open Price")
        axes[0,1].set_ylabel("Close Price")
        axes[0,1].set_title(f"DBSCAN Clustering\nSilhouette Score: {dbscan_silhouette:.3f}")
        plt.colorbar(scatter2, ax=axes[0,1])
        
        # Cluster size comparison
        kmeans_counts = np.bincount(kmeans_labels)
        dbscan_counts = np.bincount(dbscan_labels[dbscan_labels >= 0])  # Exclude noise (-1)
        
        x_pos = np.arange(max(len(kmeans_counts), len(dbscan_counts)))
        width = 0.35
        
        axes[1,0].bar(x_pos - width/2, np.pad(kmeans_counts, (0, len(x_pos) - len(kmeans_counts))), 
                     width, label='K-Means', alpha=0.7)
        axes[1,0].bar(x_pos + width/2, np.pad(dbscan_counts, (0, len(x_pos) - len(dbscan_counts))), 
                     width, label='DBSCAN', alpha=0.7)
        axes[1,0].set_xlabel("Cluster ID")
        axes[1,0].set_ylabel("Number of Points")
        axes[1,0].set_title("Cluster Sizes")
        axes[1,0].legend()
        
        # Feature space visualization (if we have Volume)
        if "Volume" in feature_cols:
            scatter3 = axes[1,1].scatter(X["Volume"], X["Close"], c=kmeans_labels, 
                                       cmap='viridis', alpha=0.6)
            axes[1,1].set_xlabel("Volume")
            axes[1,1].set_ylabel("Close Price")
            axes[1,1].set_title("K-Means: Volume vs Close")
            plt.colorbar(scatter3, ax=axes[1,1])
        else:
            # Elbow method for optimal k
            inertias = []
            k_range = range(1, 8)
            for k in k_range:
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                km.fit(X_scaled)
                inertias.append(km.inertia_)
            
            axes[1,1].plot(k_range, inertias, 'bo-')
            axes[1,1].set_xlabel("Number of Clusters (k)")
            axes[1,1].set_ylabel("Inertia")
            axes[1,1].set_title("Elbow Method for Optimal k")
        
        plt.tight_layout()
        
        # Ensure static directory exists
        script_dir = os.path.dirname(os.path.abspath(__file__))
        static_dir = os.path.join(script_dir, "static")
        os.makedirs(static_dir, exist_ok=True)
        plt.savefig(os.path.join(static_dir, "clustering.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Clustering visualization saved. K-means silhouette: {kmeans_silhouette:.3f}")
        return True
        
    except Exception as e:
        print(f"❌ Error in clustering: {str(e)}")
        return False
