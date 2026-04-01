import pandas as pd
import numpy as np


def calculate_income_outcomes(df, treatment_year=2013, h=4):

    target_year = treatment_year + h
    option_a = df[df['year'] == target_year][['unique_person_id', 'income']].copy()
    option_a['Y_long_horizon'] = np.log(option_a['income'] + 1)
    
    
    post_years = range(treatment_year + 1, treatment_year + h + 1)
    avg_income = df[df['year'].isin(post_years)].groupby('unique_person_id')['income'].mean()
    option_b = np.log(avg_income + 1).reset_index(name='Y_avg_post')

    
    delta = 0.95
    option_c_list = []
    
    for pid, group in df[df['year'].isin(post_years)].groupby('unique_person_id'):
        cumulative = 0
        group = group.sort_values('year')
        for k, (_, row) in enumerate(group.iterrows(), start=1):
            cumulative += (delta**(k-1)) * row['income']
        option_c_list.append({'unique_person_id': pid, 'Y_cumulative': cumulative})
    
    option_c = pd.DataFrame(option_c_list)

    baseline_year = treatment_year - 2
    
    inc_th = df[df['year'] == target_year][['unique_person_id', 'income']]
    inc_t_minus_1 = df[df['year'] == baseline_year][['unique_person_id', 'income']]
    
    option_d = pd.merge(inc_th, inc_t_minus_1, on='unique_person_id', suffixes=('_post', '_pre'))
    option_d['Y_growth'] = np.log(option_d['income_post'] + 1) - np.log(option_d['income_pre'] + 1)


    results = option_a[['unique_person_id', 'Y_long_horizon']]
    results = results.merge(option_b, on='unique_person_id', how='outer')
    results = results.merge(option_c, on='unique_person_id', how='outer')
    results = results.merge(option_d[['unique_person_id', 'Y_growth']], on='unique_person_id', how='outer')
    
    return results

data = pd.read_excel("outcome_not_null_add_race.xlsx")
df = data["PID", "OUTCOME_2019", "OUTCOME_2021"]

calculate_income_outcomes()