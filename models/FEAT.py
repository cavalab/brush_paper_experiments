from feat import Feat, FeatRegressor, FeatClassifier 
import pandas as pd


def model(estimator, feature_names=None, top_n=1):
    model_str = estimator.cfeat_.get_eqn()

    # Here we replace "|" with "" to handle
    # protected sqrt (expressed as sqrt(|.|)) in FEAT) 
    model_str = model_str.replace('|','')

    # use python syntax for exponents
    model_str = model_str.replace('^','**')

    return model_str


def complexity(estimator):
    
    return estimator.get_n_nodes() + 2*estimator.get_n_params() + 2*estimator.get_dim()


# 500,000 evaluations = 250,000 with 1 backprop iteration
pop_sizes = [100, 500, 1000]
gs = [2500, 500, 250]
lrs = [0.1, 0.3]
hyper_params = []
# for p, g in zip(pop_sizes, gs):
#     for lr in lrs:
#         hyper_params.append({
#             'pop_size':[p],
#             'gens':[g],
#             'lr':[lr]
#         })

feat_args_kw = {
    'pop_size' : 100,
    'gens' : 100,
    'max_time' : 60*60, # 1 hrs. Your algorithm should have this feature
    'max_depth' : 6,
    'max_stall' : 0,
    'verbosity' : 0, # Try to keep it quiet
    'batch_size' : 100,
    'functions' : ['+','-','*','/','^2','^3','sqrt','sin','cos','exp','log'],
    'otype' : 'f'
}

clf = FeatClassifier(**feat_args_kw)

reg = FeatRegressor(**feat_args_kw)

name = 'FEAT'
