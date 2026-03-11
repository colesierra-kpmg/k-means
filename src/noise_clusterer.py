from tqdm import tqdm

import numpy as np
import random
import matplotlib.pyplot as plt

"""
This module performs k-means clustering on an input array with random
existing-point selection for initialization, downwards-only
convergence, and distortion optimization throughout multiple
initializations.

Clusters are 0-indexed and added as a first entry within each input
data row.

Visualization uses matplotlib scatter plots.
"""

# =================================
# === CLUSTERING INITIALIZATION ===
# =================================

def _choose_centroid(
    noise_array
):
    """
    Returns a centroid by choosing a random point in the input data

    Args:
        noise_array = A numpy array containing clusters of points for
                      identification

    Returns:
        centroid = A numpy array containing a single random point from
                   noise_array
    """
    # Find input data dimensionality
    dimensions = noise_array.shape[1]

    # Choose an initial centroid guess
    # Get the number of rows (data points) in the array
    num_rows = noise_array.shape[0]

    # Generate a random index from 0 to num_rows - 1
    random_index = np.random.randint(0, num_rows)

    # Use the random index to select the entire row (data point)
    centroid = noise_array[random_index]

    return centroid


def _choose_centroids(
    noise_array,
    n_clusters: int
):
    """
    Selects a random point for each cluster's initialization

    Args:
        noise_array = A numpy array containing clusters of points for
                      identification
        n_clusters = The number of clusters for data point assocation

    Returns:
        centroids = A numpy array containing random points from
                    noise_array
    """
    # Initialize all centroid locations
    centroids = np.zeros((n_clusters, noise_array.shape[1]))
    for c in range(n_clusters):
        centroids[c] = _choose_centroid(noise_array)

    return centroids


# ===========================
# === CLUSTER ASSOCIATION ===
# ===========================

def _assign_points(
    noise_array,
    centroids,
    n_clusters: int
):
    """
    Returns a cluster index for the data points in noise_array by
    choosing their closest respective clusters, starting at cluster 0

    Args:
        noise_array = A numpy array containing clusters of points for
                      identification
        centroids = A numpy array containing random points from
                    noise_array
        n_clusters = The number of clusters for data point assocation
        
    Returns:
        Output array structure: [closest centroid c]
    """

    # Initialize the output array
    assignment_array = np.zeros((noise_array.shape[0], 1),dtype=int)

    # 1. For each data point, find the closest centroid
    for i in range(noise_array.shape[0]):
        smallest_dist = float('inf')  # Start with an infinitely large distance
        closest_centroid_index = -1

        # Loop through all centroids to find the closest one to point i
        for c in range(n_clusters):
            # Calculate distance from the current point to the current centroid
            distance = np.linalg.norm(noise_array[i] - centroids[c])
            
            # If this centroid is closer, update the smallest distance
            if distance < smallest_dist:
                smallest_dist = distance
                closest_centroid_index = c
        
        # 2. After checking all centroids, assign the result for point i
        assignment_array[i] = [closest_centroid_index]

    return assignment_array


def _zip_centroids_to_data(
    centroids,
    noise_array
):
    """
    Zips the cluster index to the input data using source order

    Args:
        noise_array = A numpy array containing clusters of points for
                      identification
        centroids = A numpy array containing random points from
                    noise_array
    
    Returns:
        clustered_array = Clusters are 0-indexed and added as a first
        entry within each input data row
    """
    # Find the number of clusters
    n_clusters = centroids.shape[0]

    # Assign points based on nearest centroids
    assignment_array = \
        _assign_points(noise_array, centroids, n_clusters)

    clustered_array = np.column_stack((assignment_array, noise_array))

    return clustered_array


# ===============================
# === MEAN VECTOR CALCULATION ===
# ===============================

def _calculate_cluster_average(
    noise_array,
    centroids,
    n_clusters: int
):
    """
    Calculates the average point (mean vector) for each cluster
    If a cluster is empty, its centroid is re-initialized to a random
    point
    
    Args:
        noise_array = A numpy array containing clusters of points for
                      identification
        centroids = A numpy array containing random points from
                    noise_array
        n_clusters = The number of clusters for data point assocation
        
    Returns:
        An array of shape (n_clusters, n_dimensions) where each row is the 
        new centroid for a cluster
    """
    # This part remains the same
    assignment_array = _assign_points(noise_array, centroids, n_clusters)
    
    n_dimensions = noise_array.shape[1]

    # 1. Initialize the new_centroids array to the required size (n_clusters) from the start.
    new_centroids = np.zeros((n_clusters, n_dimensions))
    
    # 2. Loop through every cluster index from 0 to n_clusters-1, NOT just the unique ones.
    for cluster_index in range(n_clusters):
        # Create a boolean mask to find which points belong to this cluster
        mask = (assignment_array[:, 0] == cluster_index)
        
        # Use the mask to select the actual points from the original array
        points_in_cluster = noise_array[mask]
        
        # 3. Check if the cluster is empty.
        if len(points_in_cluster) > 0:
            # If the cluster has points, calculate the mean as before.
            average_point = np.mean(points_in_cluster, axis=0)
            new_centroids[cluster_index] = average_point
        else:
            # If the cluster is empty, re-initialize its centroid to a random 
            # point from the original dataset. This prevents the cluster from dying.
            print(f"WARNING: Cluster {cluster_index} is empty. Re-initializing centroid.")
            random_point_index = np.random.choice(len(noise_array))
            new_centroids[cluster_index] = noise_array[random_point_index]
            
    return new_centroids


# ===========================
# === CLUSTER CONVERGENCE ===
# ===========================

def _converge_single_set(
    noise_array,
    n_clusters: int,
    max_iters: int
):
    """
    Runs k-means using random points as starting centroids

    Args:
        noise_array = A numpy array containing clusters of points for
                      identification
        n_clusters = The number of clusters for data point assocation
        max_iters = The total number of iterations to run (unless
                    converged sooner)

    Returns:
        new_centroids = The optimal array of centroids for the
                        set of centroid starting points
    """
    # Set baseline convergence values
    distance = float('inf')
    iter = 0

    # 1. Kickstart convergence with random point selection
    centroids = _choose_centroids(noise_array, n_clusters)

    # 2. Calculate mean vector for the points closest to each centroid
    new_centroids = \
        _calculate_cluster_average(noise_array, centroids, n_clusters)

    # 3. Calculate distance traveled by centroid(s)
    new_distance = np.linalg.norm(new_centroids - centroids)

    # 4. Iterate until convergence
    while new_distance < distance and iter < max_iters:
        # Reset threshold variables serving convergence detection
        distance = new_distance.copy()
        centroids = new_centroids.copy()
        iter += 1

        new_centroids = \
            _calculate_cluster_average(
                noise_array, centroids, n_clusters
            )
        
        new_distance = np.linalg.norm(new_centroids - centroids)
        #print(new_distance)

        #if iter % 25 == 0 or iter == 1:
            #print(f"Iteration {iter} distance reduction: {new_distance:e}")

    #print("Convergence acheived after iteration",iter)
    return new_centroids


# ==============================
# === BEST CLUSTER DISCOVERY ===
# ==============================

def _compute_distortion(
    set_centroids,
    noise_array
):
    """
    Computes the squared sum of distances of each point to its
    associated cluster

    Args:
        set_centroids = A set of centroids for which to calculate
                        the distortion
        noise_array = A numpy array containing clusters of points for
                      identification
                
    Returns:
        distortion = The squared sum of distances of each point to its
                     associated cluster
    """
    n_points = noise_array.shape[0]

    # Centroid-indexed raw points - [centroid, dim 1, ..., dim d]
    set_clustered_array = \
        _zip_centroids_to_data(set_centroids, noise_array)

    # Total distance between raw points and their respective centroids
    distortion = 0.

    for i in range(n_points):
        point = set_clustered_array[i,1:]
        centroid_idx = set_clustered_array[i,0]
        centroid_loc = set_centroids[int(centroid_idx)]

        sq_distance = (np.linalg.norm(point - centroid_loc)) ** 2
        distortion += sq_distance / n_points

    return distortion


def _converge_multi_set(
    noise_array,
    n_clusters: int,
    max_iters: int,
    n_sets: int
):
    """
    Runs k-means on an input array with random existing-point
    selection for initialization, downwards-only convergence, and
    distortion optimization throughout multiple initializations

    Args:
        noise_array = A numpy array containing clusters of points for
                      identification
        n_clusters = The number of clusters for data point assocation
        max_iters = The total number of iterations to run (unless
                    converged sooner)
        n_sets = The number of sets of centroids to initialize for
                 cluster consideration

    Returns:
        best_centroids = The optimal array of centroids for all
                         centroid starting sets
    """
    dimensions = noise_array.shape[1]
    best_centroids = np.zeros((1,dimensions))
    best_set = -1

    lowest_distortion = float('inf')

    for i in tqdm(range(n_sets)):
        #print(f"= SET {i} =")
        set_centroids = \
            _converge_single_set(noise_array, n_clusters, max_iters)
        set_distortion = \
            _compute_distortion(set_centroids, noise_array)
        #print(f"SET {i} DISTORTION:",set_distortion)
        
        if set_distortion <= lowest_distortion:
            lowest_distortion = set_distortion
            best_centroids = set_centroids
            best_set = i
    
    print(
        "=== BEST SET ===\n"
        f"Set {best_set} distortion: {lowest_distortion}"
    )

    return best_centroids


# ==================================
# === MASTER CLUSTERING FUNCTION ===
# ==================================

def run_k_means(
    noise_array,
    n_clusters: int,
    max_iters: int,
    n_sets: int
):
    """
    Runs k-means on an input array with random existing-point
    selection for initialization, downwards-only convergence, and
    distortion optimization throughout multiple initializations

    Args:
        noise_array = A numpy array containing clusters of points for
                      identification
        n_clusters = The number of clusters for data point assocation
        max_iters = The total number of iterations to run (unless
                    converged sooner)
        n_sets = The number of sets of centroids to initialize for
                 cluster consideration

    Returns:
        clustered_array = A numpy array of input data points prefixed
                          with their associated cluster index
    """
    centroids = \
        _converge_multi_set(
            noise_array=noise_array,
            n_clusters=n_clusters,
            max_iters=max_iters,
            n_sets=n_sets
        )

    clustered_array = \
        _zip_centroids_to_data(
            centroids=centroids,
            noise_array=noise_array
        )

    return clustered_array


# =====================
# === VISUALIZATION ===
# =====================

def _visualize_clusters_2d(
    clustered_array
):
    """
    Displays a 2D scatter plot of clustered data points
    Assumes clustered_array has 4 columns: cluster_id, x, y

    Args:
        clustered_array = A numpy array containing data points
                          prefixed by their assigned cluster index
    """
    # 1. Slice the array to separate the data
    # The first column (index 0) is the cluster index
    cluster_indices = clustered_array[:, 0]
    # The second column (index 1) is the x-coordinate
    x_coords = clustered_array[:, 1]
    # The third column (index 2) is the y-coordinate
    y_coords = clustered_array[:, 2]

    # 2. Create the plot
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(x_coords, y_coords, c=cluster_indices, cmap='viridis', alpha=0.7)

    # 3. Add labels and a title for clarity
    ax.set_title('Cluster Visualization')
    ax.set_xlabel('X-coordinate')
    ax.set_ylabel('Y-coordinate')
    ax.grid(True)

    # 4. Add a legend/colorbar to identify the clusters
    legend1 = ax.legend(*scatter.legend_elements(), title="Clusters")
    ax.add_artist(legend1)

    # 5. Show the plot
    plt.show()


def _visualize_clusters_3d(
    clustered_array
):
    """
    Displays a 3D scatter plot of clustered data points
    Assumes clustered_array has 4 columns: cluster_id, x, y, z

    Args:
        clustered_array = A numpy array containing data points
                          prefixed by their assigned cluster index
    """
    # 1. Slice the array to separate the data
    # The first column (index 0) is the cluster index
    cluster_indices = clustered_array[:, 0]
    # The second column (index 1) is the x-coordinate
    x_coords = clustered_array[:, 1]
    # The third column (index 2) is the y-coordinate
    y_coords = clustered_array[:, 2]
    # ## Change: The fourth column (index 3) is the z-coordinate
    z_coords = clustered_array[:, 3]

    # 2. Create the 3D plot
    fig = plt.figure(figsize=(12, 10))  # ## Change: Use plt.figure for more control
    # ## Change: Add a subplot with a '3d' projection
    ax = fig.add_subplot(111, projection='3d')
    
    # ## Change: Add the 'z_coords' to the scatter plot call
    scatter = ax.scatter(x_coords, y_coords, z_coords, c=cluster_indices, cmap='viridis', alpha=0.7, s=50)

    # 3. Add labels and a title for clarity
    ax.set_title('3D Cluster Visualization', fontsize=16)
    ax.set_xlabel('X-coordinate')
    ax.set_ylabel('Y-coordinate')
    # ## Change: Add a label for the Z-axis
    ax.set_zlabel('Z-coordinate')

    ax.grid(True)

    # 4. Add a legend/colorbar to identify the clusters
    legend1 = ax.legend(*scatter.legend_elements(), title="Clusters")
    ax.add_artist(legend1)

    # 5. Show the plot
    plt.show()


def visualize_clusters(
    clustered_array
):
    """
    Displays a 2D or 3D scatter plot of clustered data points
    Assumes clustered_array has 3 or 4 columns: cluster_id, x, y(, z)

    Args:
        clustered_array = A numpy array containing data points
                          prefixed by their assigned cluster index
    """
    dimensions = clustered_array.shape[1] - 1
    accepted_dimensions = (2,3)

    if dimensions not in accepted_dimensions:
        raise ValueError(f"Cannot visualize data with {dimensions} dimensions")
    
    if dimensions == 2: _visualize_clusters_2d(clustered_array)
    if dimensions == 3: _visualize_clusters_3d(clustered_array)