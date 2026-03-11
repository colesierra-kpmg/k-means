import numpy as np
import random
import matplotlib.pyplot as plt

"""
This module is meant to provide multidimensional noise arrays with
different possible synthesis methods. It also offers scatter plot
visualization for the synthesized data.

Output arrays contain float values ranging from 0 to 1.

Visualization uses matplotlib scatter plots.
"""

# ======================
# === DATA SYNTHESIS ===
# ======================

def _generate_coord(
    radius: float
):
    """
    Generates a (float) centroid coordinate

    Iterates until associated cluster point(s) can only lie within the
    acceptable range 0 to 1

    Args:
        radius (optional) = The minimum required distance from the
                            dimension perimeter for a generated
                            coordinate
    
    Returns:
        coord = A positive float value ranging from 0 to 1
    """
    # === GENERATE LIST OF ACCEPTABLE FLOAT VALUES
    # Generate centroid coordinate
    coord = random.random()

    if radius:
        # Regenerate centroid coordinate if out of bounds
        while coord < radius or coord > (1-radius):
            #print("Centroid coordinate out of range. Regenerating...")
            coord = random.random()
        #print("GENERATED COORD: ",coord)
    else:
        coord = random.random()
        #print("GUESS COORD:",coord)

    return coord


def generate_random_noise(
    size: int,
    dimensions: int
):
    """
    Generates an array of random noise where x does not determine y
    
    Args:
        size = number of points
        dimensions = number of axes for which to supply points

    Returns:
        random_array = A numpy array containing random points
    """
    random_array = np.zeros((size, dimensions))

    for i in range(size):
        # Create a tuple of random floats for each dimension
        random_array[i] = tuple(random.random() for _ in range(dimensions))

    return random_array


def _generate_cluster(
    size: int,
    dimensions: int,
    radius : float
):
    """
    Generates a single noisy cluster around a random center with
    the provided radius and dimensionality

    The centroid is generated such that no points reside outside a
    0 to 1 range

    Args:
        size = number of points comprising cluster
        dimensions = number of axes for data
        radius = maximum distance for cluster point generation from
                 its centroid
    
    Returns:
        cluster_array = A numpy array containing a cluster of points
    """
    # Generate cluster centroid
    centroid = \
        np.array(
            [
                [_generate_coord(radius=radius) \
                    for d in range(dimensions)]
            ]
        )
    
    # Initialize cluster array according to size & dimensionality
    cluster_array = np.zeros((size, dimensions))

    # Generate cluster points
    for i in range(size): # Exclude centroid itself
        for d in range(dimensions):
            random_offset = (random.random() * 2) - 1
            
            cluster_array[i, d] = \
                (random_offset * radius) + centroid[0,d]
            
    return cluster_array


def _combine_generators(
    size: int,
    dimensions: int,
    n_clusters: int,
    radius: float
):
    """
    Combines the outputs of multiple generators based on the internal
    parameter dict

    Args:
        size = total number of points to generate
        dimensions = number of axes for generated data
        n_clusters = number of clusters to generate
        radius = maximum distance for cluster point generation from
                 its centroid

    Returns:
        combined_noise_array = A numpy array containing points from
                               random and nonrandom data generators
    """
    # Create a list to hold the generated cluster arrays
    cluster_list = []
    
    # Calculate the base size for each cluster and the remainder
    base_cluster_size = size // n_clusters
    remainder = size % n_clusters
    
    for i in range(n_clusters):
        # Add the remainder to the last cluster to ensure the total size is correct
        cluster_size = base_cluster_size + (remainder if i == n_clusters - 1 else 0)
        
        if cluster_size > 0:
            # Generates a cluster
            cluster_array = \
                _generate_cluster(
                    size=cluster_size,
                    dimensions=dimensions,
                    radius=radius
                )
            cluster_list.append(cluster_array)
    
    # Efficiently combine all cluster arrays at once
    if cluster_list:
        combined_noise_array = np.vstack(cluster_list)
    else:
        # Return an empty array with the correct shape if size is 0
        combined_noise_array = np.empty((0, dimensions))
        
    return combined_noise_array


# ==========================
# === MASTER SYNTHESIZER ===
# ==========================

def generate_clusters(
    size: int,
    dimensions: int,
    n_clusters: int,
    random_noise: float,
    radius: float
):
    """
    Generates noisy clusters around a random center with the provided
    radius and dimensionality

    Args:
        size = combined number of points in clusters
        dimensions = number of axes for data
        radius = maximum distance for cluster point generation from
                 its centroid
    
    Returns:
        clusters_array = A numpy array containing clusters of points
    """
    if size < 1:
        print("Number of points is less than 1. \
            No points will generate.")
        return np.zeros((0, dimensions))

    # Allocate number of random & nonrandom points
    n_random_points = int(size * random_noise)
    n_nonrandom_points = size - n_random_points

    # Initialize arrays as empty
    random_array = np.zeros((0, dimensions))
    nonrandom_array = np.zeros((0, dimensions))

    # Generate random noise array
    if n_random_points >= 1:
        random_array = \
            generate_random_noise(
                size=n_random_points,
                dimensions=dimensions
            )

    # Generate nonrandom noise array
    #print(f"# NONRANDOM POINTS: {n_nonrandom_points}")
    #print(f"# RANDOM POINTS   : {n_random_points}")
    if n_nonrandom_points >= 1:
        nonrandom_array = \
            _combine_generators(
                size=n_nonrandom_points,
                dimensions=dimensions,
                n_clusters=n_clusters,
                radius=radius
            )

    # Using np.vstack is slightly more explicit for vertical stacking.
    clusters_array = np.vstack((random_array, nonrandom_array))

    #print("# POINTS IN OUTPUT ARRAY",clusters_array.shape[0])

    # Output noise array
    return clusters_array


# =====================
# === VISUALIZATION ===
# =====================

def _visualize_noise_2d(noise_array):
    """
    Displays a 2D scatter plot of data points
    
    Args:
        noise_array = A numpy array containing 2D data
    """
    x_coords = noise_array[:, 0]
    y_coords = noise_array[:, 1]
    plt.grid(True)
    plt.title("Raw Data (Unclustered)")
    plt.scatter(x_coords, y_coords)
    plt.show()

def _visualize_noise_3d(
    noise_array
):
    """
    Displays a 3D scatter plot of data points
    
    Args:
        noise_array = A numpy array containing 3D data
    """
    # 1. Slice the array to separate the data
    x_coords = noise_array[:, 0]
    y_coords = noise_array[:, 1]
    z_coords = noise_array[:, 2]

    # 2. Create the 3D plot
    fig = plt.figure(figsize=(12, 10))  # ## Change: Use plt.figure for more control
    # ## Change: Add a subplot with a '3d' projection
    ax = fig.add_subplot(111, projection='3d')
    
    # ## Change: Add the 'z_coords' to the scatter plot call
    scatter = ax.scatter(x_coords, y_coords, z_coords, alpha=0.7, s=50)

    # 3. Add labels and a title for clarity
    ax.set_title('Raw Data (Unclustered)', fontsize=16)
    ax.set_xlabel('X-coordinate')
    ax.set_ylabel('Y-coordinate')
    # ## Change: Add a label for the Z-axis
    ax.set_zlabel('Z-coordinate')

    ax.grid(True)

    # 4. Show the plot
    plt.show()


def visualize_noise(
    noise_array
):
    """
    Displays a scatter plot of either 2D or 3D data points

    Args:
        noise_array = A numpy array containing 2D or 3D data
    """
    dimensions = noise_array.shape[1]
    accepted_dimensions = (2,3)

    if dimensions not in accepted_dimensions:
        raise ValueError(f"Cannot visualize data with {dimensions} dimensions")
    
    if dimensions == 2: _visualize_noise_2d(noise_array)
    if dimensions == 3: _visualize_noise_3d(noise_array)


# =================
# === EXECUTION ===
# =================

if __name__ == "__main__":

    noise_array = \
        generate_clusters(
            size=1000,
            dimensions=2,
            n_clusters=3,
            random_noise=0.3,
            radius=0.1
        )
    #print(noise_array)

    visualize_noise(noise_array)