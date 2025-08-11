# Brush version used in the ablation experiment

from .Brush import *

updated_args_kw = brush_args_kw.copy()
updated_args_kw['functions'] = [f for f in updated_args_kw['functions']
                                if 'Split' not in f]

updated_args_kw['scorer'] = 'average_precision_score'

clf = BrushClassifier(
    **updated_args_kw
) 

updated_args_kw['scorer'] = 'mse'
reg = BrushRegressor(
    **updated_args_kw
) 

name = 'Brush_noMAB_noSplit'