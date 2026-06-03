import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

def visualize_dino_feature_magnitude(features, output_path, \
  title='Distribution of DINO Feature Magnitudes'):
    """
    Visualizes the distribution of DINO feature magnitudes (L2 norm).

    Args:
        features (np.array): A 2D numpy array where each row is a feature vector.
        title (str): Title for the plot.
    """
    if len(features) == 0:
        print("No features to visualize magnitude.")
        return
    feature_magnitudes = np.linalg.norm(features, axis=1)

    plt.figure(figsize=(10, 6))
    sns.histplot(feature_magnitudes, bins=50, kde=True)
    plt.title(title)
    plt.xlabel('Feature Magnitude (L2 Norm)')
    plt.ylabel('Frequency')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(output_path, dpi=300)


def plot_similar_images(query_image_path, most_similar_paths, least_similar_paths, display_transform, title="Image Similarity"):
    """
    Plots the query image, most similar, and least similar images.
    """
    if not query_image_path or (not most_similar_paths and not least_similar_paths):
        print("No images to plot for similarity visualization.")
        return

    num_results = len(most_similar_paths) if most_similar_paths else 0
    fig = plt.figure(figsize=(15, 8))

    # Plot Query Image
    plt.subplot(2, num_results + 1, 1)
    try:
        query_image = Image.open(query_image_path).convert('RGB')
        plt.imshow(display_transform(query_image).permute(1, 2, 0))
        plt.title(f"Query Image")
        plt.axis('off')
    except FileNotFoundError:
        plt.title(f"Query Image (Not Found)")
        plt.axis('off')

    # Plot Most Similar Images
    for i, img_path in enumerate(most_similar_paths):
        plt.subplot(2, num_results + 1, i + 2)
        try:
            img = Image.open(img_path).convert('RGB')
            plt.imshow(display_transform(img).permute(1, 2, 0))
            plt.title(f"Sim: N/A") # Similarity score would need to be passed
            plt.axis('off')
        except FileNotFoundError:
            plt.title(f"Sim: N/A (Not Found)")
            plt.axis('off')

    # Plot Least Similar Images
    for i, img_path in enumerate(least_similar_paths):
        plt.subplot(2, num_results + 1, num_results + 3 + i)
        try:
            img = Image.open(img_path).convert('RGB')
            plt.imshow(display_transform(img).permute(1, 2, 0))
            plt.title(f"Sim: N/A") # Similarity score would need to be passed
            plt.axis('off')
        except FileNotFoundError:
            plt.title(f"Sim: N/A (Not Found)")
            plt.axis('off')

    plt.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

def visualize_dino_feature_angle_distribution(features, query_feature=None, title='Distribution of Angles Between Features and Query'):
    """
    Visualizes the distribution of angles between DINO features and a query feature.
    (Placeholder - actual implementation would involve geodesic distances)
    """
    print("Angle distribution visualization not fully implemented yet in this helper function.")
    print("To implement, one would typically convert features to unit vectors, calculate dot products, and then arccos.")
    if features.shape[0] == 0:
        print("No features to visualize angles.")
        return

    # Example of a dummy plot if query_feature is not provided
    if query_feature is None:
        print("Query feature not provided for angle distribution. Showing a dummy plot or skipping.")
        return

    # Convert features to unit vectors
    features_norm = features / np.linalg.norm(features, axis=1, keepdims=True)
    query_feature_norm = query_feature / np.linalg.norm(query_feature)

    # Calculate cosine similarity (dot product for unit vectors)
    cosine_similarities = np.dot(features_norm, query_feature_norm.T).flatten()
    # Convert cosine similarity to angle in degrees
    angles_rad = np.arccos(np.clip(cosine_similarities, -1.0, 1.0)) # Clip to avoid numerical issues
    angles_deg = np.degrees(angles_rad)

    plt.figure(figsize=(10, 6))
    sns.histplot(angles_deg, bins=50, kde=True)
    plt.title(title)
    plt.xlabel('Angle (Degrees)')
    plt.ylabel('Frequency')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()
