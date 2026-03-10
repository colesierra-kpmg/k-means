# K-Means Clustering Program

This project implements the k-means clustering algorithm in Python. It can generate sample clustered data with noise and then use the algorithm to find the original cluster centers.

## Installation

1.  Clone the repository.
2.  Create and activate a virtual environment:
    ```bash
    python -m venv .venv
    source .venv/Scripts/activate
    ```
3.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

The main script `main.py` can be run from the command line with various arguments to control the data generation and k-means algorithm.

**Basic execution:**
```bash
python main.py
```

**To run with visualization:**
```bash
python main.py --visualize
```

### Command-Line Arguments

To see all available options, run:
```bash
python main.py --help
```

#### Data Generation Parameters
*   `--size`: Number of data points to generate. (Default: 1000)
*   `--dimensions`: Number of dimensions for the data. (Default: 3)
*   `--n_clusters`: Number of clusters to create. (Default: 3)
*   `--random_noise`: Amount of random noise to add. (Default: 0.1)
*   `--radius`: Radius of the clusters. (Default: 0.1)

#### K-Means Algorithm Parameters
*   `--max_iters`: Maximum number of iterations for the algorithm. (Default: 500)
*   `--n_sets`: Number of different centroid initializations to try. (Default: 100)

#### Other Options
*   `--visualize`: If included, displays plots of the generated and clustered data.