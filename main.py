import matplotlib.pyplot as plt
from zlib import crc32
import numpy as np

TINY = np.finfo(float).tiny

def combinations(elements, slots, current = [], result = []):
    if len(current) == slots:
        return result.append(current)

    for el in elements:
        combinations(elements, slots, current + [el], result)
    return result

def init_base():
    """Given a point on the grid, returns an consistent orientation in [0, 1]"""
    def bytes_to_float(b): return float(crc32(b) & 0xffffffff)
    return lambda point: np.cos(bytes_to_float(point.data.tobytes()))

def get_bound_points(inner_point, masks):
    """Given a point, returns the extremes of the bounding shape"""
    return [np.array([f(v) for (v, f) in zip(inner_point, mask)])
        for mask in masks]

def noise(base, point, masks):
    """Returns the noise in a specific point according to the base"""
    bound_points = get_bound_points(point, masks)
    dim = point.size
    
    # Compute the noise at the edges
    grid_noise = [base(bp) for bp in bound_points]

    # Compute the normalized l2 distance between the inner point
    # and all the edges of the bounding polygon
    distances = [1 - np.linalg.norm(point - bp) / np.sqrt(dim)
        for bp in bound_points]

    # Weight the noise at the edges by the distance to the edges
    noisy_weights = [d * p for (d, p) in zip(distances, grid_noise)]

    # Compute the average and map to [0, 1]
    return np.mean(noisy_weights)

if __name__ == "__main__":
    base = init_base()

    # Cardinality of the space
    dim = 2
    
    # Each extreme will be obtained by applying ceil or floor
    # to all coordinates
    on, off = np.ceil, np.floor
    masks = combinations([on, off], dim)
    
    # Plot the region between 0 and max (granularity)
    max = 30

    # Sqrt of number of points in the grid over [0, max]^dim
    N = 100

    # Compute grid as a list of N*N vectors in [0, max]^dim
    X, Y = np.mgrid[TINY:max-TINY:complex(N), TINY:max-TINY:complex(N)]
    positions = np.vstack([X.ravel(), Y.ravel()]).T

    # Compute noise for every point
    perlin = np.zeros(N**dim)
    for index, point in enumerate(positions):
        perlin[index] = noise(base, point, masks)
    print(perlin)

    # Display noise
    fig, ax = plt.subplots()
    ax.imshow(perlin.reshape((N, ) * dim))

    plt.savefig("perlin.png")
