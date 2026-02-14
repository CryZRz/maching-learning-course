#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan  5 23:41:04 2026

@author: chris
"""
#Bosques aleatorios

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 7 - Support Vector Regression (SVR)/Python/Position_Salaries.csv"

#importar el dataset
dataset = pd.read_csv(path)

X = dataset.iloc[:, 1:2].values
y = dataset.iloc[:, 2].values


#Dividir el dataset en conjunto de entramineto y conjunto de test
"""
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test =  train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0
    )
"""

#Escalado de variables
#from sklearn.preprocessing import StandardScaler
#sc_X = StandardScaler()
#_train = sc_X.fit_transform(X_train)
#X_test = sc_X.transform(X_test)

#Ajustar la regresion con el datset
from sklearn.ensemble import RandomForestRegressor
regression = RandomForestRegressor(n_estimators = 300, random_state = 0)
regression.fit(X, y)

#Prediccion de nuestros modelos
y_pred = regression.predict([[6.5]])

#Visualizacon de los resultados del modelo polinomico
X_grid = np.arange(min(X), max(X), 0.01)
X_grid = X_grid.reshape(len(X_grid), 1)
plt.scatter(X, y, color = "red")
plt.plot(X_grid, regression.predict(X_grid), color = "blue")
plt.title("Modelo de regresion polinomica ")
plt.xlabel("Posicion del empleado")
plt.ylabel("Sueldo en $")
plt.show()