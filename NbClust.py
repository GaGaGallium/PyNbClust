"""
Python implementation of NbClust R package for determining the optimal number of clusters.

This module implements 30 cluster validity indices to determine the optimal number of clusters

Example Usage:
    >>> from NbClust import NbClust
    >>> from sklearn.cluster import KMeans
    >>> from sklearn.datasets import make_blobs
    
    # Generate sample data
    >>> X, _ = make_blobs(n_samples=300, centers=5, random_state=42)
    
    # Initialize with KMeans estimator
    >>> kmeans = KMeans(random_state=42)
    >>> nb = NbClust(estimator=kmeans, data=X, min_nc=2, max_nc=10)
    
    # Compute all indices
    >>> results = nb.fit()
    >>> print(results..results)
    
    # Get optimal cluster number recommendations
    >>> recommendation_list = [result.results[key]["best_k"] for key in result.results.keys()]
    >>> recommendation_count = [recommendation_list.count(x) for x in set(recommendation_list)]
    >>> plt.bar(x = np.unique(recommendation_list), height=recommendation_count)
    >>> plt.xlabel('Number of clusters')
    >>> plt.ylabel('Number of Recommendations')
    >>> plt.show()
    
    # Draw plots for Hubert Statistic and D index
    >>> nb.draw(figsize=(10, 8))
References:
Charrad et al. (2014). NbClust: An R Package for Determining the Relevant Number of Clusters
"""

import numpy as np
from math import pi
from scipy.stats import f
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (calinski_harabasz_score, 
                             silhouette_score, 
                             davies_bouldin_score)
import matplotlib.pyplot as plt
import warnings

class NbClust:
    def __init__(self, estimator, data=None, index="all", *,
                 diss=None, distance="euclidean", min_nc=2, max_nc=15, alpha_beale=0.1, refer_num=10, random_state=None):
        """
        Initialize NbClust with clustering parameters and validation indices configuration.
        
        Parameters:
        -----------
        estimator : estimator object implementing 'fit'
            Scikit-learn compatible clustering estimator (e.g., KMeans, AgglomerativeClustering).
            Must implement `fit` method.
            
        data : array-like, shape (n_samples, n_features), optional
            Input data matrix. Either data or diss must be provided.
            
        index : str or list, optional (default="all")
            Cluster validity indices to compute. Options:
            - "all": Computes 26 standard indices (excluding computationally intensive ones)
            - "alllong": Computes all 30 indices including gap, gamma, gplus and tau
            - str: Single index name (e.g., "silhouette")
            - list: Custom list of indices (e.g., ["ch", "dunn", "gap"])
            
        diss : array-like, shape (n_samples, n_samples), optional
            Precomputed dissimilarity/distance matrix. Either data or diss must be provided.
            
        distance : str, optional (default="euclidean")
            Distance metric to use when computing distances from data.
            Supported metrics: "euclidean", "manhattan", "cosine", etc.
            
        min_nc : int, optional (default=2)
            Minimum number of clusters to evaluate (inclusive).
            
        max_nc : int, optional (default=15)
            Maximum number of clusters to evaluate (inclusive).
            
        refer_num : int, optional (default=10)
            Number of reference datasets to generate for gap statistic.
            
        Attributes:
        ----------
        labels : dict
            Cluster labels for each k (key: number of clusters, value: labels array)
        results : dict
            Computed index values (key: index name, value: list of values per k)
        wgss : list
            Within-group sum of squares for each k
        bgss : list 
            Between-group sum of squares for each k
        wg : list
            Within-group dispersion matrices
        bg : list
            Between-group dispersion matrices
        """
        self.estimator = estimator
        self.data = np.array(data) if data is not None else None
        self.diss = np.array(diss) if diss is not None else None
        self.labels = {}
        self.distance = distance
        self.min_nc = min_nc
        self.max_nc = max_nc
        self.index = index
        self._validate_parameters()
        self.results = {}
        
        self.wg = [0] * min_nc  # Within-group dispersion matrix
        self.bg = [0] * min_nc  # Between-group dispersion matrix
        self.wgss = [0] * min_nc  # Within-group sum of squares
        self.bgss = [0] * min_nc  # Between-group sum of squares
        self.cluster_sizes = [0] * min_nc
        self.cluster_centers = [0] * min_nc
        self.within_dist = []  # Within-cluster distances
        self.between_dist = []  # Between-cluster distances
        
        self.alpha_beale = alpha_beale  # Alpha parameter for Beale index
        self.refer_num = refer_num  # Number of reference data for gap statistic
        self.random_state = random_state
        self.s_plus = []
        self.s_minus = []
        
            
        if isinstance(self.index, str) and self.index == "all":
            self.indices = [
                "kl", "ch", "hartigan", "ccc", "scott", "marriot", 
                "trcovw", "tracew", "friedman", "rubin", "cindex",
                "db", "silhouette", "duda", "pseudot2", "beale",
                "ratkowsky", "ball", "ptbiserial", "frey",
                "mcclain", "dunn", 
                "hubert", "sdindex", "dindex", "sdbw"
            ]    # Remove "gap", "gamma", "gplus", and "tau" because of high computational demand
        elif isinstance(self.index, str) and self.index == "alllong":
            self.indices = [
                "kl", "ch", "hartigan", "ccc", "scott", "marriot", 
                "trcovw", "tracew", "friedman", "rubin", "cindex",
                "db", "silhouette", "duda", "pseudot2", "beale",
                "ratkowsky", "ball", "ptbiserial", "gap", "frey",
                "mcclain", "gamma", "gplus", "tau", "dunn", 
                "hubert", "sdindex", "dindex", "sdbw"
            ]
        else:
            self.indices = [self.index] if isinstance(self.index, str) else self.index

    def fit(self):
        """
        Fit clustering models for each k in [min_nc, max_nc] and compute validity indices.
        
        This method performs the following steps:
        1. Computes distance matrix if not provided
        2. Fits clustering models for each k in [min_nc, max_nc]
        3. Stores cluster labels for each k
        4. Computes all specified validity indices
        5. Stores results in self.results
        
        Notes:
        ------
        - For hierarchical clustering methods, this fits the model once and extracts 
          clusters for each k by cutting the dendrogram.
        - For partitional methods like KMeans, this fits a separate model for each k.
        - Computationally intensive indices (e.g., gap statistic) may take longer.
        
        Returns:
        --------
        self : object
            Fitted instance of NbClust class with the following attributes updated:
            - labels: dict of cluster assignments {k: labels_array}
            - results: dict of index values {index_name: [values_per_k]}
            - wgss: list of within-cluster sum of squares for each k
            - bgss: list of between-cluster sum of squares for each k
            - wg: list of within-group dispersion matrices
            - bg: list of between-group dispersion matrices
            
        Example:
        -------
        >>> nb = NbClust(estimator=KMeans(), data=X, min_nc=2, max_nc=10)
        >>> nb.fit()  # Computes all indices for k=2 to 10
        >>> nb.results['silhouette']  # Silhouette scores for each k
        """
        if self.diss is None:
            self.diss = squareform(pdist(self.data, self.distance))
        
        for i in range(self.min_nc, self.max_nc + 1):
            self.estimator.set_params(n_clusters=i)
            self.estimator.fit(self.data)
            self.labels[i] = self.estimator.labels_
        self.results = self.evaluate()
        
        return self
    
    def _validate_parameters(self):
        """Validate input parameters with more detailed checks"""
        
        if self.data is None and self.diss is None:
            raise ValueError("Either data or dissimilarity matrix must be provided")
            
        if self.data is not None and self.diss is not None:
            raise ValueError("Only one of data or dissimilarity matrix should be provided")
            
        if (self.max_nc - self.min_nc) < 2:
            raise ValueError("The difference between min_nc and max_nc must be at least 2")
            
        if self.min_nc < 1:
            raise ValueError("min_nc must be at least 1")
            
        if self.max_nc <= self.min_nc:
            raise ValueError("max_nc must be greater than min_nc")
        
    def evaluate(self):
        """
        Compute all specified cluster validity indices for each cluster number.
        
        This method:
        1. Checks if distance matrix is needed and computes it if necessary
        2. Computes intermediate metrics (WGSS, BGSS, distances) required by indices
        3. Calls each index method to compute final values
        
        Notes:
        ------
        - Some indices require precomputed metrics (WGSS, BGSS, etc.)
        - The method dynamically computes only what's needed based on requested indices
        - Results are stored in self.results for later access
        
        Returns:
        --------
        dict
            Dictionary where:
            - Key: index name (str)
            - Value: list of index values for each k in [min_nc, max_nc]
            
        Example:
        -------
        >>> nb = NbClust(estimator=KMeans(), data=X, min_nc=2, max_nc=10)
        >>> nb.fit()
        >>> results = nb.evaluate()
        >>> results['silhouette']  # [0.5, 0.6, ...] for k=2 to 10
        """
        if self.diss is None:
            list_of_need_diss = ["silhouette", "dunn", "mcclain", "gamma", "gplus", "tau", 
                                 "cindex", "ptbiserial", "hubert", "all", "alllong"]
            if set(self.indices).intersection(list_of_need_diss):
                self.diss = squareform(pdist(self.data, self.distance))
        
        # Compute all needed metrics for each cluster number
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            # Compute WGSS and related metrics if needed
            list_of_need_wgss = ["hartigan", "ball", "gap", "ccc", "scott", "marriot", 
                                "friedman", "rubin", "sdindex", "all", "alllong"]
            if set(self.indices).intersection(list_of_need_wgss):
                wgss, sizes, centers, wg = self._compute_wgss(labels, self.data)
                self.wgss.append(wgss)
                self.cluster_sizes.append(sizes)
                self.cluster_centers.append(centers)
                self.wg.append(wg)
                
            # Compute BGSS if needed
            list_of_need_bgss = ["kl", "ccc", "scott", "marriot", "friedman", "rubin", 
                               "all", "alllong"]
            if set(self.indices).intersection(list_of_need_bgss):
                bgss, bg = self._compute_bgss(labels, self.data)
                self.bgss.append(bgss)
                self.bg.append(bg)
            
            # Compute distances and related metrics if needed
            list_of_need_dist = ["gamma", "gplus", "tau"]
            if set(self.indices).intersection(list_of_need_dist):
                w, b, p, m = self._compute_dist(labels)
                self.within_dist.append(w)
                self.between_dist.append(b)
                self.s_plus.append(p)
                self.s_minus.append(m)                  
        
        # Compute all indices
        results = {}
        for index in self.indices:
            results[index] = getattr(self, index)()
            
        return results

    def _compute_all_indices(self, labels, n_clusters):
        indices = {
            "ch": self.ch(labels),
            "duda": self.duda(labels),
            "pseudot2": self.pseudot2(labels),
            "cindex": self.cindex(labels),
            "gamma": self.gamma(labels),
            "beale": self.beale(labels),
            "ccc": self.ccc(labels),
            "ptbiserial": self.ptbiserial(labels),
            "gplus": self.gplus(labels),
            "db": self.db(labels),
            "frey": self.frey(labels),
            "hartigan": self.hartigan(labels),
            "tau": self.tau(labels),
            "ratkowsky": self.ratkowsky(labels),
            "scott": self.scott(labels),
            "marriot": self.marriot(labels),
            "ball": self.ball(labels),
            "trcovw": self.trcovw(labels),
            "tracew": self.tracew(labels),
            "friedman": self.friedman(labels),
            "mcclain": self.mcclain(labels),
            "rubin": self.rubin(labels),
            "kl": self.kl(labels),
            "silhouette": self.silhouette(labels),
            "gap": self.gap(labels),
            "dindex": self.dindex(labels),
            "dunn": self.dunn(labels),
            "hubert": self.hubert(labels),
            "sdindex": self.sdindex(labels),
            "sdbw": self.sdbw(labels)
        }
        return indices
    
    def _compute_wgss(self, labels, data=None):
        """
        Compute within-group sum of squares (WGSS) and related metrics.
        
        This method calculates:
        1. Total within-cluster sum of squares (WGSS)
        2. Cluster sizes
        3. Cluster centers
        4. Within-group dispersion matrix
        
        Parameters:
        -----------
        labels : array-like, shape (n_samples,)
            Cluster labels for each data point.
            
        data : array-like, shape (n_samples, n_features), optional
            Input data matrix. If None, uses self.data.
            
        Returns:
        --------
        tuple: (wgss, cluster_sizes, centers, wg)
            wgss : float
                Total within-cluster sum of squares
            cluster_sizes : list
                Number of points in each cluster
            centers : list of arrays
                Cluster centers (means) for each cluster
            wg : array-like, shape (n_features, n_features)
                Within-group dispersion matrix
                
        Notes:
        ------
        - WGSS is calculated as trace of the within-group dispersion matrix
        - For empty clusters, size is 0 and center is undefined
        - Used by indices requiring within-cluster metrics (e.g., Hartigan, Ball)
        """
        if data is None:
            raise ValueError("Data matrix is required")
        n, p = data.shape
        cluster_sizes = []
        centers = []
        wg = np.zeros([p,p])
        for cluster in np.unique(labels):
            cluster_points = data[labels == cluster]
            cluster_sizes.append(len(cluster_points))
            center = np.mean(cluster_points, axis=0)
            centers.append(center)
            cluster_points -= center
            wg += np.dot(cluster_points.T, cluster_points)
        
        wgss = np.linalg.trace(wg)
        return wgss, cluster_sizes, centers, wg

    def _compute_bgss(self, labels, data=None):
        """
        Compute between-group sum of squares (BGSS) and between-group dispersion matrix.
        
        This method calculates:
        1. Total between-cluster sum of squares (BGSS)
        2. Between-group dispersion matrix (bg)
        
        Parameters:
        -----------
        labels : array-like, shape (n_samples,)
            Cluster labels for each data point.
            
        data : array-like, shape (n_samples, n_features), optional
            Input data matrix. If None, uses self.data.
            
        Returns:
        --------
        tuple: (bgss, bg)
            bgss : float
                Total between-cluster sum of squares
            bg : array-like, shape (n_features, n_features)
                Between-group dispersion matrix
                
        Notes:
        ------
        - BGSS is calculated as trace of the between-group dispersion matrix
        - Used by indices requiring between-cluster metrics (e.g., KL, CCC)
        - BGSS + WGSS = Total sum of squares (TSS)
        """
        if data is None:
            raise ValueError("Data matrix is required")
        overall_mean = np.mean(data, axis=0)
        n, p = data.shape
        bg = np.zeros([p,p])
        for cluster in np.unique(labels):
            cluster_points = data[labels == cluster]
            if len(cluster_points) > 0:
                center = np.mean(cluster_points, axis=0)
                center -= overall_mean
                bg += np.dot(center.T, center) * len(cluster_points)
        bgss = np.linalg.trace(bg)
        return bgss, bg
    
    def _compute_dist(self, labels):
        """
        Compute within-cluster distances and between-cluster distances
        
        Args:
            labels: Cluster labels for each data point
            
        Returns:
            float: Total between-cluster sum of squares
        """
        k = len(np.unique(labels))
        within_dist = []
        for cluster in np.unique(labels):
            mask = labels == cluster
            if np.sum(mask) < 2:
                continue
            within_dist.extend(self.diss[mask][:, mask][np.triu_indices(np.sum(mask), k=1)])
        between_dist = []
        for j in range(k):
            for l in range(j+1, k):
                mask_j = labels == np.unique(labels)[j]
                mask_l = labels == np.unique(labels)[l]
                between_dist.extend(self.diss[mask_j][:, mask_l].flatten())
        s_plus = 0
        s_minus = 0
        for w in within_dist:
            for b in between_dist:
                if w < b:
                    s_plus += 1
                elif w > b:
                    s_minus += 1       
        return within_dist, between_dist, s_plus, s_minus
    
    def _find_merged_clusters(self, labels_more, labels_less):
        less = len(np.unique(labels_less))
        cluster = {}
        for i in range(less):
            positions = [idx for idx, label in enumerate(labels_less) if label == i]
            if positions:
                corresponding_labels = [labels_more[pos] for pos in positions]
                unique_labels = set(corresponding_labels)
                cluster[i] = unique_labels
        merge_mapping = {}
        for cluster_less, clusters_more in cluster.items():
            if len(clusters_more) > 1:
                merge_mapping[cluster_less] = list(clusters_more)
        
        return merge_mapping
    
    def ch(self):
        """
        Calinski-Harabasz index implementation
        
        The CH index is defined as:
            CH(k) = [B(k)/(k-1)] / [W(k)/(n-k)]
        where:
        - B(k): Between-cluster sum of squares (BGSS)
        - W(k): Within-cluster sum of squares (WGSS)
        - n: Number of data points
        - k: Number of clusters
        
        Interpretation:
        - Higher values indicate better clustering
        - Measures ratio of between-cluster to within-cluster dispersion
        - Also known as Variance Ratio Criterion
        
        Reference: 
        Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis.
        
        Returns:
        --------
        list
            List of CH index values for each cluster number from min_nc to max_nc
        """  
        results = []
        for i in range(self.min_nc, self.max_nc + 1):
            results.append(calinski_harabasz_score(self.data, self.labels[i]))
        return {"best_k": results.index(max(results)) + self.min_nc, "all_index": results}
        
    def silhouette(self):
        """
        Silhouette index implementation
        
        The Silhouette index measures how similar an object is to its own cluster
        compared to other clusters. For each point:
        - a: Mean distance to all points in the same cluster
        - b: Mean distance to all points in the nearest neighboring cluster
        - Silhouette score: (b - a) / max(a, b)
        
        Key Properties:
        - Range: [-1, 1], higher values indicate better clustering
        - Requires at least 2 clusters to compute
        - Sensitive to cluster density and separation
        - Works well with convex and non-convex clusters
        
        Reference:
        Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation
        and validation of cluster analysis.
        
        Returns:
        --------
        list
            List of mean silhouette scores for each cluster number from min_nc to max_nc
            (0 for k=1 as undefined)
        """
        results = []
        for i in range(self.min_nc, self.max_nc + 1):
            if i < 2:
                results.append(0)
                continue
            results.append(silhouette_score(self.diss, self.labels[i], metric=self.distance))
        return {"best_k": results.index(max(results)) + self.min_nc, "all_index": results}
            
    def db(self):
        """
        Davies-Bouldin index implementation
        
        The DB index measures the average similarity between each cluster and its most 
        similar cluster, where similarity is defined as:
            R_ij = (s_i + s_j) / d_ij
        where:
        - s_i: Average distance between points in cluster i and its centroid
        - d_ij: Distance between cluster centroids i and j
        
        Key Properties:
        - Range: [0, ∞), lower values indicate better clustering
        - Computes average of maximum R_ij values for each cluster
        - Sensitive to cluster density and separation
        - Works well with convex clusters
        
        Reference:
        Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure.
        
        Returns:
        --------
        list
            List of DB index values for each cluster number from min_nc to max_nc
        """                
        results = []
        for i in range(self.min_nc, self.max_nc + 1):
            results.append(davies_bouldin_score(self.data, self.labels[i]))
        return {"best_k": results.index(min(results)) + self.min_nc, "all_index": results}
            
    def dunn(self):
        """
        Dunn index implementation
        
        The Dunn index measures the ratio of:
        - Minimum inter-cluster distance (separation)
        - Maximum intra-cluster diameter (compactness)
        
        Key Properties:
        - Range: [0, ∞), higher values indicate better clustering
        - Sensitive to noise and outliers
        - Works well with compact, well-separated clusters
        - Computationally intensive for large datasets
        
        Formula:
            D(k) = min_{i<j} d(C_i, C_j) / max_{1≤l≤k} diam(C_l)
        where:
        - d(C_i, C_j): Distance between clusters i and j
        - diam(C_l): Diameter of cluster l (maximum intra-cluster distance)
        
        Reference:
        Dunn, J. C. (1974). Well-separated clusters and optimal fuzzy partitions.
        
        Returns:
        --------
        list
            List of Dunn index values for each cluster number from min_nc to max_nc
            (0 for k=1 as undefined)
        """
        results = []
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            clusters = np.unique(labels)
            k = len(clusters)
            if k == 1:
                results.append(0)
                continue

            inter = np.zeros(k)
            for j, cluster in enumerate(clusters):
                mask = labels == cluster
                if np.sum(mask) > 1:
                    inter[j] = np.max(self.diss[mask][:, mask])
                else:
                    inter[j] = 0
            max_inter = np.max(inter)
            
            min_intra = np.inf
            for j in range(k):
                for l in range(j+1, k):
                    mask_j = labels == clusters[j]
                    mask_l = labels == clusters[l]
                    min_dist = np.min(self.diss[mask_j][:, mask_l])
                    if min_dist < min_intra:
                        min_intra = min_dist
                        
            results.append(min_intra / max_inter if max_inter > 0 else 0)
        return {"best_k": results.index(max(results)) + self.min_nc, "all_index": results}
            
    def hartigan(self):
        """
        Hartigan index implementation
        
        The Hartigan index measures the relative improvement in within-cluster 
        dispersion when increasing k. Defined as:
            H(k) = [(W(k)/W(k+1)) - 1] * (n - k - 1)
        where:
        - W(k): Within-cluster sum of squares for k clusters
        - n: Number of data points
        
        Interpretation:
        - The maximum difference between hierarchy levels indicates the correct number of clusters
        - Monitors reduction in WGSS when increasing k
        - Works well with hierarchical clustering methods
        
        Reference:
        Hartigan, J. A. (1975). Clustering algorithms.
        
        Returns:
        --------
        list
            List of Hartigan index values for each cluster number from min_nc to max_nc - 1
        """
        results = []
        n = len(self.data)
        for i in range(self.min_nc, self.max_nc):
            labels = self.labels[i]
            k = len(np.unique(labels))
            wgss_k = self.wgss[i]
            wgss_k1 = self.wgss[i+1]
            if wgss_k1 == 0:
                results.append(0)
                continue
            results.append((wgss_k / wgss_k1 - 1) * (n - k - 1))
        diff = list(np.abs(np.diff(results)))
        
        return {"best_k": diff.index(max(diff)) + self.min_nc + 1, "all_index": results}
        
    def kl(self):
        """
        Krzanowski-Lai index implementation
        
        The KL index measures the relative improvement in between-cluster 
        dispersion when increasing k. Defined as:
            KL(k) = abs((B(k)/B(k+1)) - 1) * (n - k - 1)
        where:
        - B(k): Between-cluster sum of squares for k clusters
        - n: Number of data points
        
        Interpretation:
        - Higher values indicate better clustering
        - Monitors improvement in BGSS when increasing k
        - Works well with hierarchical clustering methods
        
        Reference:
        Krzanowski, W. J., & Lai, Y. T. (1988). A criterion for determining the number
        of groups in a data set using sum-of-squares clustering.
        
        Returns:
        --------
        list
            List of KL index values for each cluster number from min_nc to max_nc - 1
        """
        results = []
        n = len(self.data)
        for i in range(self.min_nc, self.max_nc):
            labels = self.labels[i]
            k = len(np.unique(labels))
            bgss_k = self.bgss[i]
            bgss_k1 = self.bgss[i+1]
            if bgss_k1 == 0:
                results.append(0)
                continue
            results.append(abs((bgss_k / bgss_k1) - 1) * (n - k - 1))
            
        return {"best_k": results.index(max(results)) + self.min_nc, "all_index": results}
        
    def ball(self):
        """
        Ball-Hall index implementation
        
        The Ball-Hall index measures the average within-cluster dispersion:
            BH(k) = sum_{i=1}^k W_i / k
        where:
        - W_i: Within-cluster sum of squares for cluster i
        - k: Number of clusters
        
        Key Properties:
        - Range: [0, ∞), lower values indicate better clustering
        - Sensitive to cluster compactness
        - Works well with spherical clusters
        
        Reference:
        Ball, G. H., & Hall, D. J. (1965). ISODATA, a novel method of data analysis
        and pattern classification.
        
        Returns:
        --------
        list
            List of Ball-Hall index values for each cluster number from min_nc to max_nc
        """
        results = []
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            k = len(np.unique(labels))
            if k == 0:
                results.append(0)
                continue
            wgss = self.wgss[i]
            results.append(wgss / k)
        diff = list(np.abs(np.diff(results)))
        
        return {"best_k": diff.index(max(diff)) + self.min_nc + 1, "all_index": results}
        
    def ratkowsky(self):
        """
        Ratkowsky-Lance index implementation
        
        The Ratkowsky-Lance index measures the ratio of between-cluster to total
        dispersion, normalized by the number of clusters. Defined as:
            RL(k) = sqrt(B(k)/T(k)) / sqrt(k)
        where:
        - B(k): Between-cluster sum of squares
        - T(k): Total sum of squares
        - k: Number of clusters
        
        Key Properties:
        - Range: [0, 1], higher values indicate better clustering
        - Sensitive to both cluster separation and compactness
        - Works well with spherical clusters
        
        Reference:
        Ratkowsky, D. A., & Lance, G. N. (1978). A criterion for determining the number
        of groups in a classification.
        
        Returns:
        --------
        list
            List of Ratkowsky-Lance index values for each cluster number from min_nc to max_nc
        """
        results = []
        overall_mean = np.mean(self.data, axis=0)
        tss_per_dim = []
        for dim in range(self.data.shape[1]):
            dim_data = self.data[:, dim]
            dim_mean = np.mean(dim_data)
            tss_per_dim.append(np.sum((dim_data - dim_mean) ** 2))
        tss_per_dim = np.array(tss_per_dim)
        
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            k = len(np.unique(labels))
            if k == 0:
                results.append(0)
                continue
            bgss_per_dim = np.zeros(self.data.shape[1])
            for cluster in np.unique(labels):
                cluster_points = self.data[labels == cluster]
                if len(cluster_points) == 0:
                    continue
                center = np.mean(cluster_points, axis=0)
                bgss_per_dim += len(cluster_points) * (center - overall_mean) ** 2
            results.append(np.sqrt(np.mean(bgss_per_dim / tss_per_dim)/k))
            
        return {"best_k": results.index(max(results)) + self.min_nc, "all_index": results}
        
    def gap(self):
        """
        Gap statistic implementation
        
        The Gap statistic compares the observed within-cluster dispersion (W_k) with 
        its expectation under a null reference distribution (E[W_k]). Defined as:
            Gap(k) = E[log(W_k)] - log(W_k)
        
        Key Properties:
        - Higher values indicate better clustering
        - Estimates the optimal k where Gap(k) is maximized
        - Requires generation of reference datasets (computationally intensive)
        - Robust to cluster shape and size
        
        Reference:
        Tibshirani, R., Walther, G., & Hastie, T. (2001). Estimating the number of 
        clusters in a data set via the gap statistic.
        
        Returns:
        --------
        tuple
            (gap_values, sk_values) where:
            - gap_values: List of Gap statistic values for each k
            - sk_values: List of standard errors for Gap(k)
        """  
        n, p = self.data.shape
        gaps = sks = []
        for i in range(self.min_nc, self.max_nc + 1):
            wgss = self.wgss[i]
            ref_wgss = []
            for i in range(self.refer_num):  # Number of reference datasets
                ref_data = np.random.uniform(low=np.min(self.data, axis=0), high=np.max(self.data, axis=0), size=(n, p), random_state=self.random_state)
                ref_labels = self.estimator.fit(ref_data).labels_
                ref_wgss.append(np.sum([
                    np.sum((ref_data[ref_labels == c] - np.mean(ref_data[ref_labels == c], axis=0)) ** 2)
                    for c in np.unique(ref_labels)
                ])) 
            l_bar = np.mean(np.log(ref_wgss))
            gap = l_bar - np.log(wgss)
            sdk = np.std(np.log(ref_wgss))
            sk = sdk * np.sqrt(1 + 1 / self.refer_num)
            gaps.append(gap)
            sks.append(sk)
            if i >= self.min_nc + 1:
                if gaps[i-self.min_nc-1] >= gaps[i-self.min_nc] - sks[i-self.min_nc]:
                    best_k = i - 1
            
        return {"best_k": best_k, "all_index": gaps}
        
    def frey(self):
        """
        Frey index implementation for hierarchical clustering
        
        The Frey index compares two consecutive levels in the hierarchy (k and k+1):
            F(k) = (db_k - db_k+1) / (dw_k - dw_k+1)
        where:
        - db_k: Mean between-cluster distance at level k
        - dw_k: Mean within-cluster distance at level k
        
        Interpretation:
        - F(k) < 1 suggests k+1 clusters may be better
        - Specifically designed for hierarchical clustering
        - Measures relative change in inter/intra-cluster distances
        
        Reference:
        Frey, T., & Van Groenewoud, H. (1972). A cluster analysis of the D2 matrix...
        
        Returns:
        --------
        list
            List of Frey index values for each cluster number from min_nc to max_nc - 1
        """
        if self.data is None:
            raise ValueError("Data matrix is required for Frey index calculation")
        if not isinstance(self.estimator, AgglomerativeClustering):
            warnings.warn("Frey index can only be applied to hierarchical clustering methods")
        
        results = []
        inter = intra = np.zeros(self.max_nc + 1)
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            clusters = np.unique(labels)
            k = len(clusters)
            nw = 0
            for j, cluster in enumerate(clusters):
                mask = labels == cluster
                if np.sum(mask) > 1:
                    inter[i] += np.sum(squareform(self.diss[mask][:, mask]))
                    nw += np.sum(mask) * (np.sum(mask) - 1) / 2
            inter[i] /= nw
            if k == 1:
                intra[i] = 0
            else:
                nb = len(labels) * (len(labels) - 1) / 2 - nw
                intra[i] = (np.sum(squareform(self.diss)) - inter[i]) / nb
            if i > 1:
                results.append((intra[i-1] - intra[i]) / (inter[i-1] - inter[i]))
            
        return {"best_k": next(i for i, x in enumerate(results) if x <= 1) + self.min_nc, "all_index": results}
        
    def mcclain(self):
        """
        McClain and Rao index implementation
        
        The McClain index measures the ratio of:
        - Mean within-cluster distance (compactness)
        - Mean between-cluster distance (separation)
        
        Key Properties:
        - Range: (0, ∞), lower values indicate better clustering
        - Sensitive to both cluster density and separation
        - Works well with spherical clusters
        
        Formula:
            M(k) = mean(within_distances) / mean(between_distances)
            
        Reference:
        McClain, E. O., & Rao, V. R. (1975). Clustering with a dissimilarity measure...
        
        Returns:
        --------
        list
            List of McClain index values for each cluster number from min_nc to max_nc
        """    
        results = []
        inter = intra = np.zeros(self.max_nc + 1)
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            clusters = np.unique(labels)
            k = len(clusters)
            nw = 0
            for j, cluster in enumerate(clusters):
                mask = labels == cluster
                if np.sum(mask) > 1:
                    inter[i] += np.sum(squareform(self.diss[mask][:, mask]))
                    nw += np.sum(mask) * (np.sum(mask) - 1) / 2
            inter[i] /= nw
            if k == 1:
                results.append(np.inf)
            else:
                nb = len(labels) * (len(labels) - 1) / 2 - nw
                intra[i] = (np.sum(squareform(self.diss)) - inter[i]) / nb
                results.append(inter[i] / intra[i])
            
        return {"best_k": results.index(min(results)) + self.min_nc, "all_index": results}
        
    def gamma(self):
        """
        Gamma index implementation
        
        The Gamma index measures the proportion of concordant pairs between:
        - Within-cluster distances (W)
        - Between-cluster distances (B)
        
        Formula:
            Γ = (S+ - S-) / (S+ + S-)
        where:
        - S+: Number of concordant pairs (W < B)
        - S-: Number of discordant pairs (W > B)
        
        Key Properties:
        - Range: [-1, 1], higher values indicate better clustering
        - Sensitive to both cluster compactness and separation
        - Computationally intensive for large datasets
        
        Reference:
        Baker, F. B., & Hubert, L. J. (1975). Measuring the power of hierarchical cluster analysis.
        
        Returns:
        --------
        list
            List of Gamma index values for each cluster number from min_nc to max_nc
        """ 
        results = []
        for i in range(self.min_nc, self.max_nc + 1):   
            if not self.between_dist[i] or not self.within_dist[i]:
                results.append(0)
                continue
            s_plus = self.s_plus[i]
            s_minus = self.s_minus[i]
            results.append((s_plus - s_minus) / (s_plus + s_minus))
     
        return {"best_k": results.index(max(results)) + self.min_nc, "all_index": results}
        
    def gplus(self):
        """
        Gplus index implementation
        
        The Gplus index measures the proportion of discordant pairs (W > B) among all pairs.
        Defined as:
            Gplus = 2 * S- / (n_t * (n_t - 1))
        where:
        - S-: Number of discordant pairs (W > B)
        - n_t: Total number of pairs (n*(n-1)/2)
        
        Key Properties:
        - Range: [0, 1], lower values indicate better clustering
        - Related to Gamma and Tau indices
        - Computationally intensive for large datasets
        
        Reference:
        Rohlf, F. J. (1974). Methods of comparing classifications.
        
        Returns:
        --------
        list
            List of Gplus index values for each cluster number from min_nc to max_nc
        """
        results = []
        n, p = self.data.shape
        for i in range(self.min_nc, self.max_nc + 1):
            if not self.between_dist[i] or not self.within_dist[i]:
                results.append(0)
                continue
            s_minus = self.s_minus[i]
            n_t = n * (n - 1) / 2
            results.append(2 * s_minus / n_t / (n_t - 1))

        return {"best_k": results.index(min(results)) + self.min_nc, "all_index": results}
        
    def tau(self):
        """
        Tau index implementation
        
        The Tau index measures the normalized difference between:
        - S+: Number of concordant pairs (W < B)
        - S-: Number of discordant pairs (W > B)
        
        Formula:
            τ = (S+ - S-) / sqrt(n_t * (n_t - 1) / 2 - t)
        where:
        - n_t: Total number of pairs (n*(n-1)/2)
        - t: Number of tied pairs (W = B)
        
        Key Properties:
        - Range: [-1, 1], higher values indicate better clustering
        - More sensitive to ties than Gamma index
        - Computationally intensive for large datasets
        
        Reference:
        Rohlf, F. J. (1974). Methods of comparing classifications.
        
        Returns:
        --------
        list
            List of Tau index values for each cluster number from min_nc to max_nc
        """
        results = []
        n, p = self.data.shape
        for i in range(self.min_nc, self.max_nc + 1):
            if not self.between_dist[i] or not self.within_dist[i]:
                results.append(0)
                continue
            # Compute Tau statistic
            s_plus = self.s_plus[i]
            s_minus = self.s_minus[i]
            n_w = np.sum(self.within_dist[i])
            n_b = np.sum(self.between_dist[i])
            n_t = n * (n - 1) / 2
            t = n_w * n_b - s_plus - s_minus
            tau = (s_plus - s_minus) / np.sqrt((n_t * (n_t - 1) / 2 - t) * n_t * (n_t - 1) / 2)
            results.append(tau)
            
        return {"best_k": results.index(max(results)) + self.min_nc, "all_index": results}
        
    def ccc(self):
        """
        Cubic Clustering Criterion (CCC) implementation
        
        The CCC index evaluates clustering quality by comparing:
        - Observed R-squared (variance explained by clustering)
        - Expected R-squared under uniform distribution
        
        Interpretation:
        - CCC > 2 suggests significant clustering
        - CCC < 0 suggests no meaningful clustering
        - Peak CCC indicates optimal cluster number
        
        Reference:
        Sarle, W. S. (1983). SAS Technical Report A-108, Cubic clustering criterion.
        
        Returns:
        --------
        list
            List of CCC values for each cluster number from min_nc to max_nc
            (0 for k=1 as undefined)
        """
        results = []
        n, p = self.data.shape
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            k = len(np.unique(labels))
            if k == 1:
                results.append(0)  # CCC is undefined for single cluster
                continue
            numerator = 0
            for cluster in np.unique(labels):
                cluster_points = self.data[labels == cluster]
                if len(cluster_points) > 0:
                    center = np.mean(cluster_points, axis=0)
                    numerator += len(cluster_points) * np.sum((center) ** 2)
            r_squared = numerator / np.sum(self.data ** 2)
            # Maybe r_squared = bgss / tss?
            eigenvalues, eigenvectors = np.linalg.eig(np.dot(self.data.T, self.data))
            s = np.sqrt(eigenvalues / (n - 1))
            upper_bound = min(p, k-1)
            v = np.prod(s[0:upper_bound])
            c = 1
            for i in range(upper_bound-1, 0, -1):
                v /= s[i]
                c = np.pow(v/k, 1/i)
                u_j = s[i] / c
                if u_j >= 1:
                    break
            p_aster = i
            e_r_squared = 1 - ((sum([1/(n+s[j]/c) for j in range(p_aster)]) +
                               sum([(s[j]/c)**2/(n+s[j]/c) for j in range(p_aster, p)])) /
                               (sum(s**2) / (c**2)) * (n-k)**2 / n * (1 + 4 / n))
            ccc = (np.log(1 - e_r_squared) - np.log(1 - r_squared)) * np.sqrt(n * p / 2) / ((0.001 + e_r_squared) ** 1.2)
            results.append(ccc)
            
        return {"best_k": results.index(max(results)) + self.min_nc, "all_index": results}
        
    def scott(self):
        """
        Scott index implementation
        
        The Scott index measures the ratio of total dispersion (T) to within-cluster 
        dispersion (W) using determinants. Defined as:
            Scott(k) = n * log(det(T)/det(W))
        where:
        - n: Number of data points
        - T: Total dispersion matrix
        - W: Within-cluster dispersion matrix
        
        Key Properties:
        - Higher values indicate better clustering
        - Based on multivariate analysis of variance (MANOVA)
        - Sensitive to cluster shape and orientation
        
        Reference:
        Scott, A. J., & Symons, M. J. (1971). Clustering methods based on likelihood ratio criteria.
        
        Returns:
        --------
        list
            List of Scott index values for each cluster number from min_nc to max_nc
        """   
        results = []
        n, p = self.data.shape
        T = np.dot(self.data.T, self.data)
        for i in range(self.min_nc, self.max_nc + 1):
            wg = self.wg[i]
            results.append(n * np.log(np.linalg.det(T) / np.linalg.det(wg)))
        diff = list(np.abs(np.diff(results)))
        
        return {"best_k": diff.index(max(diff)) + self.min_nc + 1, "all_index": results}
        
    def marriot(self):
        """
        Marriot index implementation
        
        The Marriot index measures the ratio of between-cluster to within-cluster 
        dispersion using determinants, weighted by k^2. Defined as:
            M(k) = k^2 * det(W)
        where:
        - W: Within-cluster dispersion matrix
        - k: Number of clusters
        
        Key Properties:
        - Higher values indicate better clustering
        - Based on multivariate analysis of variance (MANOVA)
        - Sensitive to cluster shape and orientation
        
        Reference:
        Marriott, F. H. C. (1971). Practical problems in a method of cluster analysis.
        
        Returns:
        --------
        list
            List of Marriot index values for each cluster number from min_nc to max_nc
        """ 
        results = []
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            k = len(np.unique(labels))
            wg = self.wg[i]
            results.append(k ** 2 * np.log(np.linalg.det(wg)))
        diff = list(np.abs(np.diff(results, n=2)))
        
        return {"best_k": diff.index(max(diff)) + self.min_nc + 1, "all_index": results}
        
    def tracew(self):
        """
        TraceW index implementation
        
        The TraceW index measures the total within-cluster sum of squares (WGSS):
            TraceW(k) = sum_{i=1}^k W_i
        where:
        - W_i: Within-cluster sum of squares for cluster i
        - k: Number of clusters
        
        Key Properties:
        - Range: [0, ∞), lower values indicate better clustering
        - Sensitive to cluster compactness
        - Works well with spherical clusters
        
        Reference:
        Milligan GW, Cooper MC (1985). An Examination of Procedures for Determining the Number of Clusters in a Data Set.
        
        Returns:
        --------
        list
            List of TraceW index values for each cluster number from min_nc to max_nc
        """
        results = []
        for i in range(self.min_nc, self.max_nc + 1):               
            results.append(self.wgss[i])
        diff = list(np.abs(np.diff(results, n=2)))
        
        return {"best_k": diff.index(max(diff)) + self.min_nc + 1, "all_index": results}
        
    def trcovw(self):
        """
        Trace of Within-Cluster Covariance (TrCovW) index implementation
        
        The TrCovW index measures the trace of the pooled within-cluster covariance matrix:
            TrCovW(k) = trace(Σ_W)
        where:
        - Σ_W: Pooled within-cluster covariance matrix
        
        Key Properties:
        - Range: [0, ∞), lower values indicate better clustering
        - Sensitive to cluster compactness
        - Works well with spherical clusters
        
        Reference:
        Milligan GW, Cooper MC (1985). An Examination of Procedures for Determining the Number of Clusters in a Data Set.
        
        Returns:
        --------
        list
            List of TrCovW index values for each cluster number from min_nc to max_nc
        """
        results = []
        for i in range(self.min_nc, self.max_nc + 1):
            wg = self.wg[i]
            results.append(np.linalg.trace(np.cov(wg)))
        diff = list(np.abs(np.diff(results)))
        
        return {"best_k": diff.index(max(diff)) + self.min_nc + 1, "all_index": results}
        
    def friedman(self):
        """
        Friedman index implementation
        
        The Friedman index measures the ratio of between-cluster to within-cluster 
        dispersion using matrix traces. Defined as:
            F(k) = trace(W^{-1} * B)
        where:
        - W: Within-cluster dispersion matrix
        - B: Between-cluster dispersion matrix
        
        Key Properties:
        - Higher values indicate better clustering
        - Based on multivariate analysis of variance (MANOVA)
        - Sensitive to cluster shape and orientation
        
        Reference:
        Friedman HP, Rubin J (1967). On Some Invariant Criteria for Grouping Data. 
        
        Returns:
        --------
        list
            List of Friedman index values for each cluster number from min_nc to max_nc
        """
        results = []
        for i in range(self.min_nc, self.max_nc + 1): 
            results.append(np.linalg.trace(np.dot(np.linalg.inv(self.wg[i]), self.bg[i])))
        diff = list(np.abs(np.diff(results)))
        
        return {"best_k": diff.index(max(diff)) + self.min_nc + 1, "all_index": results}
        
    def rubin(self):
        """
        Rubin index implementation
        
        The Rubin index measures the ratio of total dispersion (T) to within-cluster 
        dispersion (W) using determinants. Defined as:
            Rubin(k) = det(T) / det(W)
        where:
        - T: Total dispersion matrix
        - W: Within-cluster dispersion matrix
        
        Key Properties:
        - Higher values indicate better clustering
        - Based on multivariate analysis of variance (MANOVA)
        - Sensitive to cluster shape and orientation
        
        Reference:
        Friedman HP, Rubin J (1967). On Some Invariant Criteria for Grouping Data. 
        
        Returns:
        --------
        list
            List of Rubin index values for each cluster number from min_nc to max_nc
        """
        results = [] 
        T = np.dot(self.data.T, self.data)
        for i in range(self.min_nc, self.max_nc + 1):
            wg = self.wg[i]
            results.append(np.linalg.det(T) / np.linalg.det(wg))
        diff = list(np.diff(results, n=2))
        
        return {"best_k": diff.index(min(diff)) + self.min_nc + 1, "all_index": results}
        
    def cindex(self):
        """
        C index implementation
        
        The C index measures the ratio of:
        - Sum of within-cluster distances (S)
        - Minimum possible sum of within-cluster distances (S_min)
        
        Formula:
            C(k) = (S - S_min) / (S_max - S_min)
        where:
        - S: Actual sum of within-cluster distances
        - S_min: Sum of smallest within-cluster distances
        - S_max: Sum of largest within-cluster distances
        
        Key Properties:
        - Range: [0, 1], lower values indicate better clustering
        - Sensitive to cluster compactness
        - Works well with spherical clusters
        
        Reference:
        Hubert, L. J., & Levin, J. R. (1976). A General Statistical Framework for Assessing Categorical
        Clustering in Free Recall.
        
        Returns:
        --------
        list
            List of C index values for each cluster number from min_nc to max_nc
        """
        results = []
        
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            within_dist = []
            for cluster in np.unique(labels):
                mask = labels == cluster
                if np.sum(mask) < 2:
                    continue
                within_dist.extend(squareform(self.diss[mask][:, mask]))
            if not within_dist:
                results.append(0)
                continue
            nw = len(within_dist)     
            min_within = np.sum(sorted(squareform(self.diss))[:nw])
            max_within = np.sum(sorted(squareform(self.diss), reverse=True)[:nw])
            sum_within = np.sum(within_dist)
            
            results.append((sum_within - min_within) / (max_within - min_within))
            
        return {"best_k": results.index(min(results)) + self.min_nc, "all_index": results}
        
    def duda(self):
        """
        Duda index implementation
        
        The Duda index measures the ratio of within-cluster dispersion between
        k and k+1 clusters. Defined as:
            Duda = (W(k) + W(l)) / W(m)
        where:
        - W(k): Within-cluster sum of squares for k clusters
        
        Interpretation:
        - The optimal number of clusters is the smallest q such that
          Duda >= critValue Duda = 1 - 2 / (pi * p) - zscore(sqrt(2 * (1 - 8 / (pi ^ 2 * p)) / (nm * p)))
        - Used to determine when to stop merging clusters
        - Works well with hierarchical clustering methods
        
        Reference:
        Duda, R. O., & Hart, P. E. (1973). Pattern classification and scene analysis.
        
        Returns:
        --------
        list
            List of Duda index values for each cluster number from min_nc to max_nc
        """
        if not isinstance(self.estimator, AgglomerativeClustering):
            warnings.warn("It is assumed that clusters Ck and Cl are merged to Cm when using Duda index.")
        results = []
        best_k = 0
        n, p = self.data.shape
        
        for i in range(self.min_nc, self.max_nc):
            labels_more = self.labels[i+1]
            labels_less = self.labels[i]
            merged_clusters = self._find_merged_clusters(labels_more, labels_less)
            cluster_m = list(merged_clusters.keys())[0]
            cluster_k, cluster_l = list(merged_clusters.values())[0]
            nm = len(labels_less[labels_less==cluster_m])
            nk = len(labels_more[labels_more==cluster_k])
            nl = len(labels_more[labels_more==cluster_l])
            wm = self._compute_wgss([0] * nm, data=self.data[labels_less==cluster_m])[0]
            wk = self._compute_wgss([0] * nk, data=self.data[labels_more==cluster_k])[0]
            wl = self._compute_wgss([0] * nl, data=self.data[labels_more==cluster_l])[0]
            duda = (wk + wl) / wm
            results.append(duda)
            if best_k == 0:
                crit_value = 1 - 2 / (pi * p) - 3.20 * np.sqrt(2 * (1 - 8 / (pi ** 2 * p)) / (nm * p))
                if duda >= crit_value:
                    best_k = i + self.min_nc
            
        return {"best_k": best_k, "all_index": results}
        
    def pseudot2(self):
        """
        Pseudo t^2 index implementation for hierarchical clustering
        
        The Pseudot2 index measures the F-statistic between two consecutive levels in the hierarchy:
            Pseudo t^2 = [(W(m) - W(k) - W(l)) / (W(k) + W(l))] * (n(k) + n(l) - 2)
        where:
        - W(m): Within-cluster dispersion before merging
        - W(k), W(l): Within-cluster dispersion of child clusters
        - n(k), n(l): Sizes of child clusters
        
        Interpretation:
        - The optimal number of clusters is the smallest q such that: 
          Pseudo t^2 <= (1 - crit_value_duda) / crit_value_duda * (n(k) + n(l) - 2)
        - Specifically designed for hierarchical clustering
        - Measures relative change in within-cluster dispersion
        
        Reference:
        Duda, R. O., & Hart, P. E. (1973). Pattern classification and scene analysis.
        
        Returns:
        --------
        list
            List of Pseudot2 index values for each cluster number from min_nc to max_nc - 1
        """
        if not isinstance(self.estimator, AgglomerativeClustering):
            warnings.warn("Pseudot2 index can only be applied to hierarchical clustering methods")
            
        results = []
        best_k = 0
        n, p = self.data.shape
        for i in range(self.min_nc, self.max_nc):
            labels_more = self.labels[i+1]
            labels_less = self.labels[i]
            merged_clusters = self._find_merged_clusters(labels_more, labels_less)
            cluster_m = list(merged_clusters.keys())[0]
            cluster_k, cluster_l = list(merged_clusters.values())[0]
            nm = len(labels_less[labels_less==cluster_m])
            nk = len(labels_more[labels_more==cluster_k])
            nl = len(labels_more[labels_more==cluster_l])
            wm = self._compute_wgss([0] * nm, data=self.data[labels_less==cluster_m])[0]
            wk = self._compute_wgss([0] * nk, data=self.data[labels_more==cluster_k])[0]
            wl = self._compute_wgss([0] * nl, data=self.data[labels_more==cluster_l])[0]
            pseudot2 = (wm - wk - wl) / (wk + wl) * (nk + nl - 2)
            results.append(pseudot2)
            if best_k == 0:
                crit_value_duda = 1 - 2 / (pi * p) - 3.20 * np.sqrt(2 * (1 - 8 / (pi ** 2 * p)) / (nm * p))
                crit_value_pseudot2 = (1 - crit_value_duda) / crit_value_duda * (nk + nl - 2)
                if pseudot2 <= crit_value_pseudot2:
                    best_k = i + self.min_nc
            
        return {"best_k": best_k, "all_index": results}
        
    def beale(self):
        """
        Beale index implementation
        
        The Beale index measures the F-statistic for testing the hypothesis that
        two clusters should be merged. Defined as:
            F = [(W(m) - W(k) - W(l)) / (p * (k-1))] / [(W(k) + W(l)) / (p * (n - k))]
        where:
        - W(m): Within-cluster dispersion before merging
        - W(k), W(l): Within-cluster dispersion of child clusters
        - p: Number of features
        - n: Number of data points
        
        Interpretation:
        - The optimal number of clusters is the smallest q such that: 
          Pseudo t^2 <= (1 - crit_value_duda) / crit_value_duda * (n(k) + n(l) - 2)
        - Specifically designed for hierarchical clustering
        - Similar to ANOVA F-test for cluster separation
        
        Reference:
        Beale, E. M. L. (1969). Euclidean cluster analysis.
        
        Returns:
        --------
        list
            List of Beale index values for each cluster number from min_nc to max_nc
        """
        if not isinstance(self.estimator, AgglomerativeClustering):
            warnings.warn("It is assumed that clusters Ck and Cl are merged to Cm when using Beale index.")
        results = []
        best_k = 0
        n, p = self.data.shape
        for i in range(self.min_nc, self.max_nc):
            labels_more = self.labels[i+1]
            labels_less = self.labels[i]
            merged_clusters = self._find_merged_clusters(labels_more, labels_less)
            cluster_m = list(merged_clusters.keys())[0]
            cluster_k, cluster_l = list(merged_clusters.values())[0]
            nm = len(labels_less[labels_less==cluster_m])
            nk = len(labels_more[labels_more==cluster_k])
            nl = len(labels_more[labels_more==cluster_l])
            wm = self._compute_wgss([0] * nm, data=self.data[labels_less==cluster_m])[0]
            wk = self._compute_wgss([0] * nk, data=self.data[labels_more==cluster_k])[0]
            wl = self._compute_wgss([0] * nl, data=self.data[labels_more==cluster_l])[0]
            beale_F = (wm - wk - wl) / (wk + wl) / (((nm - 1) / (nm - 2)) * np.pow(2, p / 2) - 1)
            results.append(beale_F)
            if best_k == 0:
                p_value = 1 - f.cdf(beale_F, p, (nm - 2) * p)
                if p_value <= self.alpha_beale:
                    best_k = i + self.min_nc
            
        return {"best_k": best_k, "all_index": results}
        
    def ptbiserial(self):
        """
        Point-biserial correlation index implementation
        
        The Ptbiserial index measures the correlation between:
        - Pairwise distances (dissimilarity)
        - Binary cluster membership (same/different cluster)
        
        Key Properties:
        - Range: [-1, 1], higher values indicate better clustering
        - Sensitive to both cluster compactness and separation
        - Computationally efficient compared to Gamma index
        
        Formula:
            Ptbiserial = (sb_bar - sw_bar) * sqrt(nw * nb / (nt ^ 2)) / σ
        where:
        - σ: Standard deviation of all distances
        
        Reference:
        Milligan GW (1980). An Examination of the Effect of Six Types of Error Perturbation on Fifteen Clustering Algorithms.
        Milligan GW (1981). A Monte Carlo Study of Thirty Internal Criterion Measures for Cluster Analysis.
        
        Returns:
        --------
        list
            List of point-biserial correlation values for each cluster number from min_nc to max_nc
        """
        results = []
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            sw = nw = 0
            for j, cluster in enumerate(np.unique(labels)):
                mask = labels == cluster
                if np.sum(mask) > 1:
                    sw += np.sum(squareform(self.diss[mask][:, mask]))
                    nw += np.sum(mask) * (np.sum(mask) - 1) / 2
            sw_bar = sw / nw
            nt = len(labels) * (len(labels) - 1) / 2
            nb = nt - nw
            sb_bar = (np.sum(squareform(self.diss)) - sw) / nb
            sd = np.std(squareform(self.diss))
            
            results.append((sb_bar - sw_bar) * np.sqrt(nw * nb / (nt ** 2)) / sd)
            
        return {"best_k": results.index(max(results)) + self.min_nc, "all_index": results}
        
    def hubert(self):
        """
        Hubert Γ statistic implementation
        
        The Hubert Γ statistic measures the correlation between:
        - Distance matrix (dissimilarity)
        - Ideal model matrix (1=same cluster, 0=different cluster)
        
        Key Properties:
        - The Hubert index is a graphical method of determining the number of clusters
        - Sensitive to both cluster compactness and separation
        - Computationally efficient for large datasets
        
        Formula:
            Γ = cov(D, M) / (σ_D * σ_M)
        where:
        - D: Distance matrix
        - M: Ideal model matrix
        - cov: Covariance
        - σ: Standard deviation
        
        Reference:
        Hubert LJ, Arabie P (1985). Comparing Partitions.
        
        Returns:
        --------
        list
            List of Hubert Γ statistic values for each cluster number from min_nc to max_nc
        """
        results = []
        
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            n = len(labels)
            model_matrix = np.zeros((n, n))
            for j in range(n):
                for k in range(n):
                    model_matrix[j,k] = 1 if labels[j] == labels[k] else 0
            dist_flat = self.diss[np.triu_indices(n, k=1)]
            model_flat = model_matrix[np.triu_indices(n, k=1)]
            cov = np.cov(dist_flat, model_flat)[0,1]
            std_dist = np.std(dist_flat)
            std_model = np.std(model_flat)
            
            results.append(cov / (std_dist * std_model) if (std_dist > 0 and std_model > 0) else 0)
        diff = list(np.abs(np.diff(results, n=2)))
        
        return {"best_k": diff.index(max(diff)) + self.min_nc + 1, "all_index": results}
        
    def sdindex(self):
        """
        SD (Scattering and Dispersion) index implementation
        
        The SD index combines:
        - Scat(q): Within-cluster scattering (compactness)
        - Dis(q): Between-cluster separation (dispersion)
        Defined as:
            SD(k) = α * Scat(k) + Dis(k)
        where:
        - Scat(k): Average normalized variance within clusters
        - Dis(k): Maximum/minimum inter-cluster distance ratio
        - α: Weighting factor based on maximum separation
        
        Key Properties:
        - Range: [0, ∞), lower values indicate better clustering
        - Balances both compactness and separation
        - Works well with spherical clusters
        
        Reference:
        Halkidi M, Vazirgiannis M, Batistakis I (2000). Quality Scheme Assessment in the Clustering Process.
        
        Returns:
        --------
        list
            List of SD index values for each cluster number from min_nc to max_nc
        """
        scat = dis = []
        
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            norm_sigma = np.linalg.norm(np.std(self.data, axis=0))  # or np.var?
            
            cluster_norms = []
            for cluster in np.unique(labels):
                cluster_data = self.data[labels == cluster]
                norm_sigma_k = np.linalg.norm(np.std(cluster_data, axis=0))  # or np.var?
                cluster_norms.append(norm_sigma_k)
            scat_q = np.mean(cluster_norms) / norm_sigma
            
            cluster_centers = self.cluster_centers[i]
            centers_dist = pdist(cluster_centers, metric=self.distance)
            d_max = np.max(centers_dist)
            d_min = np.min(centers_dist[centers_dist != 0])
            dis_q = d_max / d_min / np.sum(centers_dist)
            
            scat.append(scat_q)
            dis.append(dis_q)
        
        alpha = dis[-1] 
        results = [alpha * scat[i] + dis[i] for i in range(self.min_nc, self.max_nc + 1)]
            
        return {"best_k": results.index(min(results)) + self.min_nc, "all_index": results}
        
    def dindex(self):
        """
        D index implementation
        
        The D index measures the difference in within-cluster dispersion between
        consecutive cluster numbers. Defined as:
            D(k) = W(k)/k - W(k-1)/(k-1)
        where:
        - W(k): Within-cluster sum of squares for k clusters
        - k: Number of clusters
        
        Interpretation:
        - The D index is a graphical method of determining the number of clusters
        - Measures relative improvement in compactness when increasing k
        - Works well with hierarchical clustering methods
        
        Reference:
        Lebart L, Morineau A, Piron M (2000). Statistique Exploratoire Multidimensionnelle.
        
        Returns:
        --------
        list
            List of D index values for each cluster number from min_nc to max_nc
        """
        results = []
        wp = [0] * (self.min_nc)
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            k = len(np.unique(labels))
            w = 0
            for cluster in np.unique(labels):
                cluster_points = self.data[labels == cluster]
                center = np.mean(cluster_points, axis=0)
                cluster_points -= center
                w += np.mean(np.linalg.norm(cluster_points, axis=1))
            wp.append(w / k)
            if i == 1:
                results.append(0)
            elif i >= 2:
                results.append(wp[i] - wp[i-1])
        diff = list(np.abs(np.diff(results, n=2)))
        
        return {"best_k": diff.index(max(diff)) + self.min_nc + 1, "all_index": results}
        
    def sdbw(self):
        """
        SDbw (Scattering and Density Between clusters) index implementation
        
        The SDbw index combines two components:
        1. Scat(k): Average within-cluster variance (compactness)
        2. Dens_bw(k): Density between clusters (separation)
        Defined as:
            SDbw(k) = Scat(k) + Dens_bw(k)
        
        Key Properties:
        - Range: [0, ∞), lower values indicate better clustering
        - Balances both compactness and separation
        - Works well with arbitrary cluster shapes
        - Robust to noise and outliers
        
        Reference:
        Halkidi, M., & Vazirgiannis, M. (2001). Clustering validity assessment:
        Finding the optimal partitioning of a data set.
        
        Returns:
        --------
        list
            List of SDbw index values for each cluster number from min_nc to max_nc
        """
        results = []
        for i in range(self.min_nc, self.max_nc + 1):
            labels = self.labels[i]
            q = len(np.unique(labels))
            norm_sigma = np.linalg.norm(np.std(self.data, axis=0))  # or np.var?
            
            cluster_norms = []
            cluster_centers = self.cluster_centers[i]
            cluster_data_list = []
            for cluster in np.unique(labels):
                cluster_data = self.data[labels == cluster]
                cluster_data_list.append(cluster_data)
                norm_sigma_k = np.linalg.norm(np.std(cluster_data, axis=0))  # or np.var?
                cluster_norms.append(norm_sigma_k)
            scat_q = np.mean(cluster_norms) / norm_sigma
            
            stdev = np.sqrt(np.sum(cluster_norms)) / q
            density_bw_sum = 0
            density_c = [np.sum(np.linalg.norm(cluster_data_list[i] - cluster_centers[i], axis=1) <= stdev) for i in range(q)]
            for i in range(q-1):
                for j in range(i+1, q):
                    u_ij = (cluster_centers[i] + cluster_centers[j]) / 2
                    data_ij = np.vstack([cluster_data_list[i], cluster_data_list[j]])
                    density_u_ij = np.sum(np.linalg.norm(data_ij -  u_ij, axis=1) <= stdev)
                    if max(density_c[i], density_c[j]) == 0:
                        warnings.warn("The density for two or more clusters to equal zero. Using one instead. ")
                        density_bw_sum += density_u_ij
                    else:
                        density_bw_sum += density_u_ij / max(density_c[i], density_c[j])
                    
            density_bw_q = density_bw_sum / (q * (q - 1) / 2)
            results.append(scat_q + density_bw_q)
        
        return {"best_k": results.index(min(results)) + self.min_nc, "all_index": results}

    def draw(self, figsize=(8, 8)):
        range_all = range(self.min_nc, self.max_nc + 1)
        range_diff = range(self.min_nc + 1, self.max_nc)
        plt.figure(figsize=figsize)
        plt.subplot(2, 2, 1)
        plt.plot(range_all, self.results["hubert"]["all_index"])
        plt.xlabel('Number of clusters')
        plt.ylabel('Hubert Statistic values')
        plt.xticks(range_all)

        plt.subplot(2, 2, 2)
        plt.plot(range_diff, np.diff(self.results["hubert"]["all_index"], n=2))
        plt.xlabel('Number of clusters')
        plt.ylabel('Hubert statistic second differences')
        plt.xticks(range_all)

        plt.subplot(2, 2, 3)
        plt.plot(range_all, self.results["dindex"]["all_index"])
        plt.xlabel('Number of clusters')
        plt.ylabel('D index values')
        plt.xticks(range_all)

        plt.subplot(2, 2, 4)
        plt.plot(range_diff, np.diff(self.results["dindex"]["all_index"], n=2))
        plt.xlabel('Number of clusters')
        plt.ylabel('D index second differences')
        plt.xticks(range_all)

        plt.tight_layout()
        plt.show()
        
        return None