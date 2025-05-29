from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from deap.tools import selRandom
from pstree.cluster_gp_sklearn import selTournamentDCD
from pstree.cluster_gp_sklearn import GPRegressor, PSTreeRegressor
from pstree.complexity_utils import tree_gp_regressor_complexity

def complexity(estimator):
    _, _, total_complexity, _ = tree_gp_regressor_complexity(estimator)
    return int(total_complexity)


def model(estimator, feature_names=None, top_n=1):
    return estimator.model()


# hyper_params = [
#     {'max_leaf_nodes': [4],
#     # 'initial_height': [None],
#      'basic_primitive': ['log,sqrt,sin,tanh']},
# ]

# for g in hyper_params:
#     g['select'] = [selRandom] if g['initial_height'] is None else [selTournamentDCD]

reg = PSTreeRegressor(regr_class=GPRegressor, tree_class=DecisionTreeRegressor,
                      height_limit=6, n_pop=25, n_gen=1_000,
                      normalize=True, basic_primitive='optimal',
                      select=selTournamentDCD, size_objective=False, afp=True)

clf = PSTreeRegressor(regr_class=GPRegressor, tree_class=DecisionTreeClassifier,
                      height_limit=6, n_pop=25, n_gen=1_000,
                      normalize=True, basic_primitive='optimal',
                      select=selTournamentDCD, size_objective=False, afp=True)

name="PSTree"