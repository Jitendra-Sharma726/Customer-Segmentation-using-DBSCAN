import pandas as pd
from sklearn.cluster import DBSCAN

class MallDBSCAN:

    def __init__(self, filepath):

        print("Loading Mall Customers dataset...")

        self.df = pd.read_csv(filepath)

        print(f"Dataset shape: {self.df.shape}")


    def prepare_data(self):

        print("\nPreparing data for clustering...")

        data = self.df[['Annual Income (k$)', 'Spending Score (1-100)']]

        print("Selected features preview:")
        print(data.head())

        return data


    def apply_dbscan(self, data):

        print("\nApplying DBSCAN clustering...")

        model = DBSCAN(eps=5, min_samples=3)

        model.fit(data)

        labels = model.labels_

        print("Cluster labels:")
        print(labels)

        return labels


    def cluster_summary(self, labels):

        print("\nCluster summary:")

        counts = pd.Series(labels).value_counts()

        print(counts)


def run_dbscan(filepath):

    model = MallDBSCAN(filepath)

    data = model.prepare_data()

    labels = model.apply_dbscan(data)

    model.cluster_summary(labels)

    return labels


if __name__ == "__main__":

    run_dbscan("Mall_customers.csv")

    print("\nDBSCAN clustering completed.")
