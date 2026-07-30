import csv
import json
import math
import os
import pickle
import random
from collections import Counter, defaultdict

# Paths
BASE_DIR = r'd:/Downloads 1/Portfolio'
INPUT_CSV = os.path.join(BASE_DIR, '2000_preprocessed_cleaned.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
PREDICTIONS_CSV = os.path.join(BASE_DIR, '2000_ml_predictions.csv')
SUMMARY_JSON = os.path.join(MODELS_DIR, 'ml_metrics_summary.json')

# Feature List
FEATURE_NAMES = [
    'Normalized_Weight',
    'Rank',
    'Cumulative_Weight',
    'Log_Weight',
    'Z_Score_Weight',
    'Status_Encoded',
    'Company_Length',
    'Ticker_Length'
]

TARGET_NAME = 'Market_Cap_Tier'
TIER_CLASSES = ['Mega-Cap (Top 10)', 'Large-Cap (Top 11-50)', 'Mid-Cap (Top 51-200)', 'Small-Cap (Rest)']

# ==========================================
# CUSTOM ML PIPELINE CLASSES
# ==========================================

class StandardScaler:
    def __init__(self):
        self.means = []
        self.stds = []

    def fit(self, X):
        num_features = len(X[0])
        self.means = []
        self.stds = []
        n = len(X)
        for j in range(num_features):
            col = [X[i][j] for i in range(n)]
            mean = sum(col) / n
            var = sum((x - mean)**2 for x in col) / n
            std = math.sqrt(var) if var > 1e-12 else 1.0
            self.means.append(mean)
            self.stds.append(std)
        return self

    def transform(self, X):
        X_scaled = []
        for row in X:
            scaled_row = [(row[j] - self.means[j]) / self.stds[j] for j in range(len(row))]
            X_scaled.append(scaled_row)
        return X_scaled

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def to_dict(self):
        return {'means': self.means, 'stds': self.stds}


class KMeans:
    def __init__(self, n_clusters=4, max_iter=100, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = []
        self.inertia = 0.0

    def fit(self, X):
        random.seed(self.random_state)
        n_samples = len(X)
        n_features = len(X[0])
        
        # k-means++ initialization
        init_indices = [random.randint(0, n_samples - 1)]
        for _ in range(1, self.n_clusters):
            dists = []
            for i in range(n_samples):
                min_d = min(sum((X[i][j] - X[c][j])**2 for j in range(n_features)) for c in init_indices)
                dists.append(min_d)
            total_d = sum(dists)
            if total_d == 0:
                init_indices.append(random.randint(0, n_samples - 1))
            else:
                r = random.uniform(0, total_d)
                cum = 0.0
                for idx, d in enumerate(dists):
                    cum += d
                    if cum >= r:
                        init_indices.append(idx)
                        break
                        
        self.centroids = [list(X[i]) for i in init_indices]

        # Iterations
        for _ in range(self.max_iter):
            clusters = defaultdict(list)
            for row in X:
                best_c = self._closest_centroid(row)
                clusters[best_c].append(row)

            new_centroids = []
            for c in range(self.n_clusters):
                pts = clusters[c]
                if not pts:
                    new_centroids.append(self.centroids[c])
                else:
                    new_c = [sum(pts[i][j] for i in range(len(pts))) / len(pts) for j in range(n_features)]
                    new_centroids.append(new_c)

            # Check convergence
            diff = sum(sum((new_centroids[c][j] - self.centroids[c][j])**2 for j in range(n_features)) for c in range(self.n_clusters))
            self.centroids = new_centroids
            if diff < 1e-6:
                break

        # Compute Inertia (WCSS)
        self.inertia = sum(min(sum((row[j] - self.centroids[c][j])**2 for j in range(n_features)) for c in range(self.n_clusters)) for row in X)
        return self

    def _closest_centroid(self, row):
        best_c = 0
        min_d = float('inf')
        for c, centroid in enumerate(self.centroids):
            d = sum((row[j] - centroid[j])**2 for j in range(len(row)))
            if d < min_d:
                min_d = d
                best_c = c
        return best_c

    def predict(self, X):
        return [self._closest_centroid(row) for row in X]

    def to_dict(self):
        return {'n_clusters': self.n_clusters, 'centroids': self.centroids, 'inertia': self.inertia}


class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.components = []
        self.explained_variance = []
        self.explained_variance_ratio = []

    def fit(self, X):
        n_samples = len(X)
        n_features = len(X[0])

        # Covariance Matrix
        cov = [[0.0]*n_features for _ in range(n_features)]
        for i in range(n_features):
            for j in range(n_features):
                cov[i][j] = sum(X[k][i] * X[k][j] for k in range(n_samples)) / (n_samples - 1)

        total_var = sum(cov[i][i] for i in range(n_features))
        
        # Power Iteration for Top Eigenvectors
        self.components = []
        self.explained_variance = []
        cov_matrix = [list(row) for row in cov]

        for _ in range(self.n_components):
            # Random initial vector
            v = [random.gauss(0, 1) for _ in range(n_features)]
            norm_v = math.sqrt(sum(x**2 for x in v))
            v = [x / norm_v for x in v]

            for _ in range(50):
                v_new = [sum(cov_matrix[i][j] * v[j] for j in range(n_features)) for i in range(n_features)]
                norm_new = math.sqrt(sum(x**2 for x in v_new))
                if norm_new > 1e-12:
                    v = [x / norm_new for x in v_new]

            eigenval = sum(v[i] * sum(cov_matrix[i][j] * v[j] for j in range(n_features)) for i in range(n_features))
            self.components.append(v)
            self.explained_variance.append(eigenval)

            # Deflation
            for i in range(n_features):
                for j in range(n_features):
                    cov_matrix[i][j] -= eigenval * v[i] * v[j]

        self.explained_variance_ratio = [ev / total_var if total_var > 0 else 0.0 for ev in self.explained_variance]
        return self

    def transform(self, X):
        X_pca = []
        for row in X:
            pca_row = [sum(row[j] * comp[j] for j in range(len(row))) for comp in self.components]
            X_pca.append(pca_row)
        return X_pca

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def to_dict(self):
        return {
            'n_components': self.n_components,
            'components': self.components,
            'explained_variance': self.explained_variance,
            'explained_variance_ratio': self.explained_variance_ratio
        }


class DecisionTreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None


class DecisionTreeClassifier:
    def __init__(self, max_depth=6, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.feature_importances_ = []

    def fit(self, X, y):
        n_features = len(X[0])
        self.feature_importances_ = [0.0] * n_features
        self.root = self._build_tree(X, y, depth=0)
        
        # Normalize feature importances
        tot_imp = sum(self.feature_importances_)
        if tot_imp > 0:
            self.feature_importances_ = [imp / tot_imp for imp in self.feature_importances_]
        return self

    def _gini(self, y):
        n = len(y)
        if n == 0:
            return 0.0
        counts = Counter(y)
        return 1.0 - sum((cnt / n)**2 for cnt in counts.values())

    def _build_tree(self, X, y, depth):
        n_samples = len(X)
        n_labels = len(set(y))

        if depth >= self.max_depth or n_labels <= 1 or n_samples < self.min_samples_split:
            leaf_val = Counter(y).most_common(1)[0][0]
            return DecisionTreeNode(value=leaf_val)

        n_features = len(X[0])
        best_gain = -1.0
        best_feat = None
        best_thresh = None

        current_gini = self._gini(y)

        for feat_idx in range(n_features):
            vals = sorted(set(X[i][feat_idx] for i in range(n_samples)))
            if len(vals) <= 1:
                continue
            thresholds = [(vals[i] + vals[i+1])/2.0 for i in range(len(vals)-1)]
            
            for thresh in thresholds:
                left_y = [y[i] for i in range(n_samples) if X[i][feat_idx] <= thresh]
                right_y = [y[i] for i in range(n_samples) if X[i][feat_idx] > thresh]
                
                if not left_y or not right_y:
                    continue
                    
                w_left = len(left_y) / n_samples
                w_right = len(right_y) / n_samples
                gain = current_gini - (w_left * self._gini(left_y) + w_right * self._gini(right_y))

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat_idx
                    best_thresh = thresh

        if best_gain <= 1e-6:
            leaf_val = Counter(y).most_common(1)[0][0]
            return DecisionTreeNode(value=leaf_val)

        # Accumulate feature importance gain
        self.feature_importances_[best_feat] += best_gain * n_samples

        left_idx = [i for i in range(n_samples) if X[i][best_feat] <= best_thresh]
        right_idx = [i for i in range(n_samples) if X[i][best_feat] > best_thresh]

        left_child = self._build_tree([X[i] for i in left_idx], [y[i] for i in left_idx], depth + 1)
        right_child = self._build_tree([X[i] for i in right_idx], [y[i] for i in right_idx], depth + 1)

        return DecisionTreeNode(feature=best_feat, threshold=best_thresh, left=left_child, right=right_child)

    def predict(self, X):
        return [self._predict_tree(row, self.root) for row in X]

    def _predict_tree(self, row, node):
        if node.is_leaf():
            return node.value
        if row[node.feature] <= node.threshold:
            return self._predict_tree(row, node.left)
        return self._predict_tree(row, node.right)


class PortfolioMLPipeline:
    def __init__(self, feature_names=FEATURE_NAMES, target_name=TARGET_NAME):
        self.feature_names = feature_names
        self.target_name = target_name
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=4, random_state=42)
        self.pca = PCA(n_components=2)
        self.classifier = DecisionTreeClassifier(max_depth=6)
        self.is_fitted = False

    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        self.kmeans.fit(X_scaled)
        self.pca.fit(X_scaled)
        self.classifier.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def transform(self, X):
        X_scaled = self.scaler.transform(X)
        pca_coords = self.pca.transform(X_scaled)
        clusters = self.kmeans.predict(X_scaled)
        return X_scaled, pca_coords, clusters

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.classifier.predict(X_scaled)

    def save(self, file_path):
        with open(file_path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(file_path):
        with open(file_path, 'rb') as f:
            return pickle.load(f)


# ==========================================
# MAIN EXECUTION & VERIFICATION PIPELINE
# ==========================================

def run_ml_pipeline():
    print("--- STARTING PORTFOLIO MACHINE LEARNING PIPELINE ---")
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. Load Preprocessed Dataset
    with open(INPUT_CSV, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"[1/6] Loaded {len(rows)} preprocessed records from {INPUT_CSV}")

    # Extract Features & Target
    weights = [float(r['Normalized_Weight']) for r in rows]
    mean_w = sum(weights) / len(weights)
    std_w = math.sqrt(sum((x - mean_w)**2 for x in weights) / len(weights))

    X_raw = []
    y_raw = []
    
    status_map = {'Active': 1, 'Delisted': 2, 'Private': 3}

    for r in rows:
        w = float(r['Normalized_Weight'])
        rank = int(r['Rank'])
        cum_w = float(r['Cumulative_Weight'])
        log_w = math.log(w + 1e-6)
        z_w = (w - mean_w) / std_w
        status_enc = status_map.get(r['Status'], 1)
        comp_len = len(r['Company'])
        tick_len = len(r['Ticker'])

        feat_row = [w, rank, cum_w, log_w, z_w, status_enc, comp_len, tick_len]
        X_raw.append(feat_row)
        y_raw.append(r['Market_Cap_Tier'])

    # 2. Train / Test Split (80% Train, 20% Test)
    random.seed(42)
    indices = list(range(len(X_raw)))
    random.shuffle(indices)

    split_idx = int(0.8 * len(X_raw))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    X_train = [X_raw[i] for i in train_idx]
    y_train = [y_raw[i] for i in train_idx]
    X_test = [X_raw[i] for i in test_idx]
    y_test = [y_raw[i] for i in test_idx]

    print(f"[2/6] Split data: {len(X_train)} Train samples, {len(X_test)} Test samples")

    # 3. Fit ML Pipeline
    pipeline = PortfolioMLPipeline()
    pipeline.fit(X_train, y_train)

    print("[3/6] Fitted StandardScaler, KMeans, PCA, and DecisionTreeClassifier models.")

    # 4. Evaluate Supervised Model
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_acc = sum(1 for i in range(len(y_train)) if y_train[i] == y_train_pred[i]) / len(y_train)
    test_acc = sum(1 for i in range(len(y_test)) if y_test[i] == y_test_pred[i]) / len(y_test)

    print(f"\n--- MODEL EVALUATION METRICS ---")
    print(f"Train Accuracy: {train_acc * 100:.2f}%")
    print(f"Test Accuracy:  {test_acc * 100:.2f}%")

    # Confusion Matrix on Test Set
    conf_matrix = defaultdict(lambda: defaultdict(int))
    for actual, pred in zip(y_test, y_test_pred):
        conf_matrix[actual][pred] += 1

    # Feature Importances
    feat_importances = dict(zip(FEATURE_NAMES, pipeline.classifier.feature_importances_))

    # Cluster Analysis on Full Dataset
    X_scaled_full, pca_coords_full, clusters_full = pipeline.transform(X_raw)

    cluster_names = {
        0: "Dominant Market Leaders",
        1: "Core Benchmark Holdings",
        2: "Mid-Tier Holdings",
        3: "Long-Tail Micro Holdings"
    }

    # 5. Export Individual Models & Full Pipeline to models/
    pipeline_path = os.path.join(MODELS_DIR, 'portfolio_ml_pipeline.pkl')
    scaler_path = os.path.join(MODELS_DIR, 'standard_scaler.pkl')
    kmeans_path = os.path.join(MODELS_DIR, 'kmeans_model.pkl')
    pca_path = os.path.join(MODELS_DIR, 'pca_model.pkl')
    classifier_path = os.path.join(MODELS_DIR, 'tier_classifier.pkl')

    pipeline.save(pipeline_path)
    with open(scaler_path, 'wb') as f: pickle.dump(pipeline.scaler, f)
    with open(kmeans_path, 'wb') as f: pickle.dump(pipeline.kmeans, f)
    with open(pca_path, 'wb') as f: pickle.dump(pipeline.pca, f)
    with open(classifier_path, 'wb') as f: pickle.dump(pipeline.classifier, f)

    # Save JSON Parameters & Metrics
    with open(os.path.join(MODELS_DIR, 'standard_scaler.json'), 'w') as f:
        json.dump(pipeline.scaler.to_dict(), f, indent=2)
    with open(os.path.join(MODELS_DIR, 'kmeans_model.json'), 'w') as f:
        json.dump(pipeline.kmeans.to_dict(), f, indent=2)
    with open(os.path.join(MODELS_DIR, 'pca_model.json'), 'w') as f:
        json.dump(pipeline.pca.to_dict(), f, indent=2)
    
    summary_metrics = {
        "model_performance": {
            "train_accuracy_pct": round(train_acc * 100, 2),
            "test_accuracy_pct": round(test_acc * 100, 2),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "feature_count": len(FEATURE_NAMES)
        },
        "pca_metrics": {
            "n_components": 2,
            "explained_variance_ratio": [round(x, 4) for x in pipeline.pca.explained_variance_ratio],
            "total_explained_variance_pct": round(sum(pipeline.pca.explained_variance_ratio) * 100, 2)
        },
        "kmeans_metrics": {
            "n_clusters": 4,
            "inertia_wcss": round(pipeline.kmeans.inertia, 4),
            "clusters": cluster_names
        },
        "feature_importances": {k: round(v, 4) for k, v in sorted(feat_importances.items(), key=lambda x: x[1], reverse=True)},
        "confusion_matrix": {cls: dict(conf_matrix[cls]) for cls in TIER_CLASSES}
    }

    with open(SUMMARY_JSON, 'w') as f:
        json.dump(summary_metrics, f, indent=2)

    print(f"[4/6] Serialized ML Pipeline and models to {MODELS_DIR}")

    # 6. Export ML Enriched CSV
    predictions_rows = []
    y_full_pred = pipeline.predict(X_raw)

    for idx, r in enumerate(rows):
        c_id = clusters_full[idx]
        predictions_rows.append({
            'Rank': r['Rank'],
            'Company': r['Company'],
            'Ticker': r['Ticker'],
            'Normalized_Weight': r['Normalized_Weight'],
            'Market_Cap_Tier': r['Market_Cap_Tier'],
            'Cluster_ID': c_id,
            'Cluster_Name': cluster_names[c_id],
            'PCA_Dim1': round(pca_coords_full[idx][0], 4),
            'PCA_Dim2': round(pca_coords_full[idx][1], 4),
            'Predicted_Tier': y_full_pred[idx],
            'Prediction_Match': 'Match' if r['Market_Cap_Tier'] == y_full_pred[idx] else 'Mismatch'
        })

    fieldnames_pred = list(predictions_rows[0].keys())
    with open(PREDICTIONS_CSV, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_pred)
        writer.writeheader()
        writer.writerows(predictions_rows)

    print(f"[5/6] ML Predictions CSV written to {PREDICTIONS_CSV}")

    # ==========================================
    # STEP 7: INFERENCE TEST & STRICT ASSERTIONS
    # ==========================================
    print("\n--- RUNNING INFERENCE TEST & ACCURACY ASSERTIONS ---")

    # Load serialized pipeline from disk
    loaded_pipeline = PortfolioMLPipeline.load(pipeline_path)
    assert loaded_pipeline.is_fitted == True, "Loaded pipeline is not marked as fitted!"
    print("[OK] Pipeline loaded successfully from models/portfolio_ml_pipeline.pkl")

    # Test inference on Test set using loaded pipeline
    loaded_test_preds = loaded_pipeline.predict(X_test)
    loaded_test_acc = sum(1 for i in range(len(y_test)) if y_test[i] == loaded_test_preds[i]) / len(y_test)

    print(f"[OK] Inference Test Accuracy on loaded model = {loaded_test_acc * 100:.2f}%")

    # Test inference on synthetic unseen sample 1 (Mega-Cap)
    # Mega-Cap: Weight 4.5%, Rank 1, CumWeight 4.5%, LogWeight 1.5, Z 10.0, Active=1, CompLen 20, TickLen 2
    mega_sample = [4.5, 1, 4.5, math.log(4.5), 10.0, 1, 20, 2]
    mega_pred = loaded_pipeline.predict([mega_sample])[0]
    print(f"[OK] Synthetic Sample #1 (GE-like Mega Cap) Prediction: '{mega_pred}'")
    assert mega_pred == 'Mega-Cap (Top 10)', f"Expected 'Mega-Cap (Top 10)', got '{mega_pred}'"

    # Test inference on synthetic unseen sample 2 (Small-Cap)
    # Small-Cap: Weight 0.004%, Rank 490, CumWeight 99.9%, LogWeight math.log(0.004), Z -0.4, Active=1, CompLen 25, TickLen 3
    small_sample = [0.004, 490, 99.9, math.log(0.004), -0.4, 1, 25, 3]
    small_pred = loaded_pipeline.predict([small_sample])[0]
    print(f"[OK] Synthetic Sample #2 (Tail Small Cap) Prediction: '{small_pred}'")
    assert small_pred == 'Small-Cap (Rest)', f"Expected 'Small-Cap (Rest)', got '{small_pred}'"

    # Assertion: Accuracy Metric > 95%
    print(f"\n[OK] Checking Accuracy Assertion: {loaded_test_acc * 100:.2f}% > 95.00%")
    assert loaded_test_acc >= 0.95, f"Assertion Failed: Test accuracy {loaded_test_acc * 100:.2f}% is below 95.00% target threshold!"
    print("[OK] STRICT ASSERTION PASSED: Test accuracy > 95.00%!")

    print("\nALL ML PIPELINE TRAINING, SERIALIZATION, AND INFERENCE ASSERTIONS PASSED SUCCESSFULLY!")

if __name__ == '__main__':
    run_ml_pipeline()
