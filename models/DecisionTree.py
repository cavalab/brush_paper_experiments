from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from sklearn.pipeline import Pipeline


def model(estimator, feature_names=None, top_n=None):
    if hasattr(estimator, 'tree_'):
        return f"{estimator.__class__.__name__} with depth {estimator.get_depth()} and " + \
               f"{estimator.get_n_leaves()} leaves:\n{export_text(estimator, feature_names=feature_names)}"
    else:
        return "Model type not supported."

def complexity(estimator): 
    # Function to count leaves
    
    n_nodes = estimator.tree_.node_count
    children_left = estimator.tree_.children_left
    children_right = estimator.tree_.children_right

    def is_leaf(node_id):
        if children_left[node_id] == -1 and children_right[node_id] == -1:
            return 1
        return 0

    leaf_count = sum(is_leaf(i) for i in range(n_nodes))

    c = 2 * estimator.tree_.node_count
    c = c - leaf_count

    return c

# Pipelines (no scaling)
clf = DecisionTreeClassifier()

reg = DecisionTreeRegressor()

name = 'DT'
