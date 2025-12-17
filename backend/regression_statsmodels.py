import statsmodels.api as sm

def ols_regression(X, y):
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()
    return model.summary().as_text()
