"""Helpers for loading and describing the built-in Wine dataset."""

from sklearn.datasets import load_wine


FEATURE_DESCRIPTIONS = {
    "alcohol": "Alcohol content.",
    "malic_acid": "Malic acid measurement.",
    "ash": "Ash measurement.",
    "alcalinity_of_ash": "Alkalinity of ash measurement.",
    "magnesium": "Magnesium measurement.",
    "total_phenols": "Total phenols measurement.",
    "flavanoids": "Flavanoids measurement.",
    "nonflavanoid_phenols": "Non-flavanoid phenols measurement.",
    "proanthocyanins": "Proanthocyanins measurement.",
    "color_intensity": "Color intensity measurement.",
    "hue": "Hue measurement.",
    "od280/od315_of_diluted_wines": "OD280/OD315 ratio for diluted wine.",
    "proline": "Proline measurement.",
}


def load_wine_data():
    """Return scikit-learn's Wine dataset with readable feature names."""
    return load_wine(as_frame=False)
