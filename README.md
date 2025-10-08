# NbClust Python Implementation

PyNbClust is a Python implementation of the R package NbClust, which provides 30 indices for determining the optimal number of clusters in a dataset.


## Installation

## Dependencies
- NumPy
- Math
- SciPy
- Scikit-learn
- Matplotlib
- Warnings

## Example Usage:

```python
from NbClust import NbClust
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# Generate sample data
X, _ = make_blobs(n_samples=300, centers=5, random_state=42)

# Initialize with KMeans estimator
kmeans = KMeans(random_state=42)
nb = NbClust(estimator=kmeans, data=X, min_nc=2, max_nc=10, index="all")

# Compute all indices
results = nb.fit()
print(results..results)

# Get optimal cluster number recommendations
recommendation_list = [result.results[key]["best_k"] for key in result.results.keys()]
recommendation_count = [recommendation_list.count(x) for x in set(recommendation_list)]
plt.bar(x = np.unique(recommendation_list), height=recommendation_count)
plt.xlabel('Number of clusters')
plt.ylabel('Number of Recommendations')
plt.show()

# Draw plots for Hubert Statistic and D index
nb.draw(figsize=(10, 8))
```


## Available Indices

The package implements 30 cluster validity indices:

| Index Name  | Reference                         | Optimal Number of Clusters Selection Rule                   |
|-------------|-----------------------------------|-------------------------------------------------------------|
| ch          | Calinski-Harabasz (1974)          | Maximum value of the index                                  |
| duda        | Duda and Hart (1973)              | Smallest number of clusters such that index > criticalValue |
| pseudot2    | Duda and Hart (1973)              | Smallest number of clusters such that index < criticalValue |
| cindex      | Hubert and Levin (1976)           | Minimum value of the index                                  |
| gamma       | Baker and Hubert (1975)           | Maximum value of the index                                  |
| beale       | Beale (1969)                      | Number of clusters such that critical value >= alpha        |
| ccc         | Sarle (1983)                      | Maximum value of the index                                  |
| ptbiserial  | Milligan (1980, 1981)             | Maximum value of the index                                  |
| gplus       | Rohlf (1974); Milligan (1981)     | Minimum value of the index                                  |
| db          | Davies and Bouldin (1979)         | Minimum value of the index                                  |
| frey        | Frey and Van Groenewoud (1972)    | Cluster level before index value < 1.00                     |
| hartigan    | Hartigan (1975)                   | Maximum difference between hierarchy levels                 |
| tau         | Rohlf (1974); Milligan (1981)     | Maximum value of the index                                  |
| ratkowsky   | Ratkowsky and Lance (1978)        | Maximum value of the index                                  |
| scott       | Scott and Symons (1971)           | Maximum difference between hierarchy levels                 |
| marriot     | Marriot (1971)                    | Maximum difference between hierarchy levels                 |
| ball        | Ball and Hall (1965)              | Maximum difference between hierarchy levels                 |
| trcovw      | Milligan and Cooper (1985)        | Maximum value of second differences between levels          |
| tracew      | Milligan and Cooper (1985)        | Maximum difference between hierarchy levels                 |
| friedman    | Friedman and Rubin (1967)         | Maximum difference between hierarchy levels                 |
| mcclain     | McClain and Rao (1975)            | Minimum value of the index                                  |
| rubin       | Friedman and Rubin (1967)         | Minimum value of second differences between levels          |
| kl          | Krzanowski and Lai (1988)         | Maximum difference between hierarchy levels                 |
| silhouette  | Rousseeuw (1987)                  | Maximum value of the index                                  |
| gap         | Tibshirani et al. (2001)          | Smallest number of clusters such that criticalValue >= 0    |
| dindex      | Lebart et al. (2000)              | Minimum value of second differences between levels          |
| dunn        | Dunn (1974)                       | Maximum value of the index                                  |
| hubert      | Hubert and Arabie (1985)          | Minimum value of second differences between levels          |
| sdindex     | Halkidi et al. (2000)             | Minimum value of the index                                  |
| sdbw        | Halkidi and Vazirgiannis (2001)   | Minimum value of the index                                  |

* Note: The selection rule for the dindex and hubert indices are graphical method in origin paper. 
  You can use the draw() method to see it.

For complete details, see the original paper and package documentation.


## References

- Original paper: Charrad, M., Ghazzal, N., Bochoucha, A. (2014). "NbClust - An R Package for Determining the Relevant Number of Clusters in a Data Set." Journal of Statistical Software 61(6), 1-36.
- Original R package: https://cran.r-project.org/web/packages/NbClust/
- Documentation: https://www.rdocumentation.org/packages/NbClust/