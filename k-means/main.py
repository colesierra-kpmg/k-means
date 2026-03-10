import argparse
from src.noise_generator import generate_clusters, visualize_noise
from src.noise_clusterer import run_k_means, visualize_clusters

def main(args):
    """
    Main function to run the k-means clustering process.
    """
    # Generate the clustered data
    noise_array = generate_clusters(
        size=args.size,
        dimensions=args.dimensions,
        n_clusters=args.n_clusters,
        random_noise=args.random_noise,
        radius=args.radius
    )
    
    # Optionally visualize the initial data
    if args.visualize:
        visualize_noise(noise_array)

    # Run the k-means algorithm
    clustered_array = run_k_means(
        noise_array=noise_array,
        n_clusters=args.n_clusters,
        max_iters=args.max_iters,
        n_sets=args.n_sets
    )
    
    # Optionally visualize the final clusters
    if args.visualize:
        visualize_clusters(clustered_array)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A k-means clustering program.")

    # Arguments for data generation
    parser.add_argument('--size', type=int, default=1000, help='Number of data points to generate.')
    parser.add_argument('--dimensions', type=int, default=3, help='Number of dimensions for the data.')
    parser.add_argument('--n_clusters', type=int, default=3, help='Number of clusters to create and find.')
    parser.add_argument('--random_noise', type=float, default=0.1, help='Amount of random noise to add.')
    parser.add_argument('--radius', type=float, default=0.1, help='Radius of the clusters.')

    # Arguments for k-means algorithm
    parser.add_argument('--max_iters', type=int, default=500, help='Maximum number of iterations for k-means.')
    parser.add_argument('--n_sets', type=int, default=100, help='Number of different centroid initializations.')

    # Optional argument for visualization
    parser.add_argument('--visualize', action='store_true', help='Flag to visualize the data and clusters.')

    args = parser.parse_args()
    main(args)