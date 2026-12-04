import pandas as pd
import numpy as np

def extrapolate_macro(df, country_col, year_col, value_col, forecast_years):
    forecasts = []

    for country, g in df.groupby(country_col):
        g = g[[year_col, value_col]].dropna()

        if len(g) < 2:
            continue  # pas assez de points pour une tendance

        slope, intercept = np.polyfit(g[year_col], g[value_col], 1)

        for year in forecast_years:
            pred = slope * year + intercept
            forecasts.append({
                country_col: country,
                year_col: year,
                value_col: max(pred, 0)  # borne physique : pas de valeurs négatives
            })

    return pd.DataFrame(forecasts)
# ============================================
# ============================================
def inverse_clr_row(clr_values):
    exp_vals = np.exp(clr_values)
    return exp_vals / exp_vals.sum() * 100