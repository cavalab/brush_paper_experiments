import numpy as np

def add_score_triage_MAP(df):
    relevant_features = ['triage_sbp', 'triage_dbp']
    
    df['score_triage_MAP'] = df['triage_sbp']*1/3 + df['triage_dbp']*2/3

    print("Variable 'add_triage_MAP' successfully added")

    return df, relevant_features, "regression"


def add_heuristic_MAP_high_risk(df):
    """
    mean arterial pressure 
    from wikipedia MAP is altered by cardiac output and systemic vascular resistance.[5]
    It is used clinically to estimate the risk of cardiovascular diseases, where a MAP of
    90 mmHg or less is low risk, and a MAP of greater than 96 mmHg represents
    "stage one hypertension" with increased risk.[3][4]

    Mean arterial pressure is a major determinant of the perfusion pressure seen by
    organs in the body. MAP levels greater than 90 mmHg increase the risk stepwise of
    having higher risk of cardiovascular diseases, such as stroke, and mortality.[3]
    """

    threshold = 90

    df, relevant_features, _ = add_score_triage_MAP(df)

    df['heuristic_MAP_high_risk'] = (df['score_triage_MAP'] >= threshold).astype(int)
    df = df.drop(columns=['score_triage_MAP'])

    print(f"Variable 'score_triage_MAP' successfully converted to 'heuristic_MAP_high_risk' based on threshold of {threshold}")
    
    return df, relevant_features, "classification"


def add_score_CCI(df):
    # Charlson . used in admission prediction

    relevant_features = ['age', 'cci_MI', 'cci_CHF', 'cci_PVD', 'cci_Stroke',
        'cci_Dementia', 'cci_Pulmonary', 'cci_PUD', 'cci_Rheumatic', 'cci_Liver1',
        'cci_Liver2', 'cci_DM1', 'cci_DM2', 'cci_Paralysis', 'cci_Renal',
        'cci_Cancer1', 'cci_Cancer2', 'cci_HIV'] 

    conditions = [
        (df['age'] < 50),
        (df['age'] >= 50) & (df['age'] <= 59),
        (df['age'] >= 60) & (df['age'] <= 69),
        (df['age'] >= 70) & (df['age'] <= 79),
        (df['age'] >= 80)
    ]
    values = [0, 1, 2, 3, 4]
    df['score_CCI'] = np.select(conditions, values)    
    df['score_CCI'] = df['score_CCI'] + df['cci_MI'] + df['cci_CHF'] + df['cci_PVD'] + \
                      df['cci_Stroke'] + df['cci_Dementia'] + df['cci_Pulmonary'] + \
                      df['cci_PUD'] + df['cci_Rheumatic'] +df['cci_Liver1']*1 + \
                      df['cci_Liver2']*3 + df['cci_DM1'] + df['cci_DM2']*2 + \
                      df['cci_Paralysis']*2 + df['cci_Renal']*2 + \
                      df['cci_Cancer1']*2 + df['cci_Cancer2']*6 + df['cci_HIV']*6

    print("Variable 'add_score_CCI' successfully added")

    return df, relevant_features, "regression"


def add_score_CART(df):
    relevant_features = ['age', 'triage_heartrate', 'triage_resprate', 'triage_dbp']

    conditions1 = [
        (df['age'] < 55),
        (df['age'] >= 55) & (df['age'] <= 69),
        (df['age'] >= 70) 
    ]
    values1 = [0, 4, 9]
    conditions2 = [
        (df['triage_resprate'] < 21),
        (df['triage_resprate'] >= 21) & (df['triage_resprate'] <= 23),
        (df['triage_resprate'] >= 24) & (df['triage_resprate'] <= 25),
        (df['triage_resprate'] >= 26) & (df['triage_resprate'] <= 29),
        (df['triage_resprate'] >= 30) 
    ]
    values2 = [0, 8, 12, 15, 22]
    conditions3 = [
        (df['triage_heartrate'] < 110),
        (df['triage_heartrate'] >= 110) & (df['triage_heartrate'] <= 139),
        (df['triage_heartrate'] >= 140) 
    ]
    values3 = [0, 4, 13]
    conditions4 = [
        (df['triage_dbp'] > 49),
        (df['triage_dbp'] >= 40) & (df['triage_dbp'] <= 49),
        (df['triage_dbp'] >= 35) & (df['triage_dbp'] <= 39),
        (df['triage_dbp'] < 35) 
    ]
    values4 = [0, 4, 6, 13]
    df['score_CART'] = np.select(conditions1, values1) + np.select(conditions2, values2) + \
                       np.select(conditions3, values3) + np.select(conditions4, values4)

    print("Variable 'Score_CART' successfully added")
    
    return df, relevant_features, "regression"


def add_heuristic_CART_deterioration(df):
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC9973173/ --> recomends a threshold of 12 to identify risk for clinical deterioration

    threshold = 12

    df, relevant_features, _ = add_score_CART(df)

    df['heuristic_CART_deterioration'] = (df['score_CART'] >= threshold).astype(int)
    df = df.drop(columns=['score_CART'])

    print(f"Variable 'Score_CART' successfully converted to 'heuristic_CART_deterioration' based on threshold of {threshold}")
    
    return df, relevant_features, "classification"


def add_score_MEWS(df):   
    relevant_features = ['triage_sbp', 'triage_heartrate', 'triage_resprate', 
                         'triage_temperature']

    conditions1 = [
        (df['triage_sbp'] <= 70),
        (df['triage_sbp'] >= 71) & (df['triage_sbp'] <= 80),
        (df['triage_sbp'] >= 81) & (df['triage_sbp'] <= 100),
        (df['triage_sbp'] >= 101) & (df['triage_sbp'] <= 199),
        (df['triage_sbp'] > 199) 
    ]
    values1 = [3, 2, 1, 0, 2]
    conditions2 = [
        (df['triage_heartrate'] <= 40),
        (df['triage_heartrate'] >= 41) & (df['triage_heartrate'] <= 50),
        (df['triage_heartrate'] >= 51) & (df['triage_heartrate'] <= 100),
        (df['triage_heartrate'] >= 101) & (df['triage_heartrate'] <= 110),
        (df['triage_heartrate'] >= 111) & (df['triage_heartrate'] <= 129),
        (df['triage_heartrate'] >= 130) 
    ]
    values2 = [2, 1, 0, 1, 2, 3]
    conditions3 = [
        (df['triage_resprate'] < 9),
        (df['triage_resprate'] >= 9) & (df['triage_resprate'] <= 14),
        (df['triage_resprate'] >= 15) & (df['triage_resprate'] <= 20),
        (df['triage_resprate'] >= 21) & (df['triage_resprate'] <= 29),
        (df['triage_resprate'] >= 30) 
    ]
    values3 = [2, 0, 1, 2, 3]
    conditions4 = [
        (df['triage_temperature'] < 35),
        (df['triage_temperature'] >= 35) & (df['triage_temperature'] < 38.5),
        (df['triage_temperature'] >= 38.5) 
    ]
    values4 = [2, 0, 2]        

    df['score_MEWS'] = np.select(conditions1, values1) + np.select(conditions2, values2) + \
                       np.select(conditions3, values3) + np.select(conditions4, values4) 

    print("Variable 'Score_MEWS' successfully added")
    
    return df, relevant_features, "regression"


def add_heuristic_MEWS_deterioration(df):
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC9973173/ --> recommend threshold of 3
    
    threshold = 3

    df, relevant_features, _ = add_score_MEWS(df)

    df['heuristic_MEWS_deterioration'] = (df['score_MEWS'] >= threshold).astype(int)
    df = df.drop(columns=['score_MEWS'])

    print(f"Variable 'Score_MEWS' successfully converted to 'heuristic_MEWS_deterioration' based on threshold of {threshold}")
    
    return df, relevant_features, "classification"
