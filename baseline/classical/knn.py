"""1-nearest-neighbour baseline (Manhattan distance)."""
from sklearn.neighbors import KNeighborsClassifier

SHUFFLE = True


def make(seed):
    return KNeighborsClassifier(n_neighbors=1, p=1)


def scale(features):
    return features != "raw_y"
