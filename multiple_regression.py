#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan  3 19:57:53 2026

@author: chris
"""

#Regresion lineal multiple
#Plantilla para el preprocesado de datos

#Importar el dataset
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 5 - Multiple Linear Regression/Python/50_Startups.csv"

#importar el dataset
dataset = pd.read_csv(path)

X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, 4].values

#codificar datos categoricos
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

ct = ColumnTransformer(
    [('one_hot_encoder', OneHotEncoder(categories='auto'), [3])],   
    remainder='passthrough'                        
)
X = np.array(ct.fit_transform(X), dtype=float)

#Evitar la trampa de las variables ficticias
X = X[:, 1:]


#Dividir el dataset en conjunto de entramineto y conjunto de test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test =  train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0
    )

#Escalado de variables
#from sklearn.preprocessing import StandardScaler
#sc_X = StandardScaler()
#X_train = sc_X.fit_transform(X_train)
#X_test = sc_X.transform(X_test)

#Ajustar el modelo de regresion lineal con el conjunto de entrenamiento
from sklearn.linear_model import LinearRegression
regression = LinearRegression()
regression.fit(X_train, y_train)

#Prediccion de los resultados en el conjunto de testing
y_pred = regression.predict(X_test)

#Construit el modelo optimo de RLM utilizando la eliminacion hacia atras
import statsmodels.api as sm
#0 en fila 1 en columna
X = np.append(arr = np.ones((50,1)).astype(int), values = X, axis=1 )
xl = 5/100 #0.05

X_opt = X[:, [0, 1, 2, 3, 4, 5]].tolist()
regression_ols = sm.OLS(endog = y, exog=X_opt).fit()
regression_ols.summary()

X_opt = X[:, [0, 1, 3, 4, 5]].tolist()
regression_ols = sm.OLS(endog = y, exog=X_opt).fit()
regression_ols.summary()

X_opt = X[:, [0, 3, 4, 5]].tolist()
regression_ols = sm.OLS(endog = y, exog=X_opt).fit()
regression_ols.summary()

X_opt = X[:, [0, 3, 5]].tolist()
regression_ols = sm.OLS(endog = y, exog=X_opt).fit()
regression_ols.summary()

X_opt = X[:, [0, 3]].tolist()
regression_ols = sm.OLS(endog = y, exog=X_opt).fit()
regression_ols.summary()


#Eliminación hacia atrás utilizando solamente p-valores
import statsmodels.formula.api as sm
def backwardElimination(x, sl):    
    numVars = len(x[0])    
    for i in range(0, numVars):        
        regressor_OLS = sm.OLS(y, x.tolist()).fit()        
        maxVar = max(regressor_OLS.pvalues).astype(float)        
        if maxVar > sl:            
            for j in range(0, numVars - i):                
                if (regressor_OLS.pvalues[j].astype(float) == maxVar):                    
                    x = np.delete(x, j, 1)    
    regressor_OLS.summary()    
    return x 
 
SL = 0.05
X_opt = X[:, [0, 1, 2, 3, 4, 5]]
X_Modeled = backwardElimination(X_opt, SL)

#Eliminación hacia atrás utilizando  p-valores y el valor de  R Cuadrado
import statsmodels.formula.api as sm
def backwardElimination(x, SL):    
    numVars = len(x[0])    
    temp = np.zeros((50,6)).astype(int)    
    for i in range(0, numVars):        
        regressor_OLS = sm.OLS(y, x.tolist()).fit()        
        maxVar = max(regressor_OLS.pvalues).astype(float)        
        adjR_before = regressor_OLS.rsquared_adj.astype(float)        
        if maxVar > SL:            
            for j in range(0, numVars - i):                
                if (regressor_OLS.pvalues[j].astype(float) == maxVar):                    
                    temp[:,j] = x[:, j]                    
                    x = np.delete(x, j, 1)                    
                    tmp_regressor = sm.OLS(y, x.tolist()).fit()                    
                    adjR_after = tmp_regressor.rsquared_adj.astype(float)                    
                    if (adjR_before >= adjR_after):                        
                        x_rollback = np.hstack((x, temp[:,[0,j]]))                        
                        x_rollback = np.delete(x_rollback, j, 1)     
                        print (regressor_OLS.summary())                        
                        return x_rollback                    
                    else:                        
                        continue    
    regressor_OLS.summary()    
    return x 
 
SL = 0.05
X_opt = X[:, [0, 1, 2, 3, 4, 5]]
X_Modeled = backwardElimination(X_opt, SL)
