from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import export_text

def model(estimator, feature_names=None, top_n=1):
    if hasattr(estimator, 'estimators_'):
        descriptions = []
        for i, tree in enumerate(estimator.estimators_[:top_n]):
            descriptions.append(
                f"Tree {i + 1} (depth {tree.get_depth()}, {tree.get_n_leaves()} leaves):\n"
                f"{export_text(tree, feature_names=feature_names)}"
            )
        return f"{estimator.__class__.__name__} with {len(estimator.estimators_)} trees:\n\n" + "\n\n".join(descriptions)
    else:
        return "estimator type not supported."


def complexity(estimator):
    # Sum complexities of all trees in the forest
    total_complexity = 0
    for tree in estimator.estimators_:
        n_nodes = tree.tree_.node_count
        children_left = tree.tree_.children_left
        children_right = tree.tree_.children_right

        def is_leaf(node_id):
            return children_left[node_id] == -1 and children_right[node_id] == -1

        leaf_count = sum(is_leaf(i) for i in range(n_nodes))
        c = 2 * n_nodes - leaf_count
        total_complexity += c

    return int(total_complexity) # cast to int to avoid json error when serializing int64

hyper_params = [{
    'n_estimators': (10, 100, 1000),
    'min_weight_fraction_leaf': (0.0, 0.25, 0.5),
    'max_features': ('sqrt','log2',None),
}]

# Pipelines (no scaling)
clf = RandomForestClassifier()

reg = RandomForestRegressor()

name = 'RF'
