import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# 1. Create simple sample customer data (e.g., Income & Spending Score)
X, _ = make_blobs(n_samples=150, centers=3, cluster_std=1.2, random_state=42)

# 2. Scale features before K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Elbow Method: try k from 1 to 6 and record inertia
k_values = range(1, 7)
inertias = []

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    print(f"k={k} -> inertia={km.inertia_:.2f}")

# Save elbow plot
plt.figure(figsize=(6, 4))
plt.plot(k_values, inertias, marker="o")
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.grid(True)
plt.tight_layout()
plt.savefig("elbow_plot.png")
print("Saved elbow_plot.png")

# 4. Fit final K-Means with chosen k=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
labels = kmeans.fit_predict(X_scaled)
print("Sample cluster labels (first 10):", labels[:10].tolist())
