#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan  5 20:06:19 2026

@author: chris
"""
#SVR Support vector machine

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
from sklearn.preprocessing import StandardScaler
sc_X = StandardScaler()
sc_y = StandardScaler()
X = sc_X.fit_transform(X)
y = sc_y.fit_transform(y.reshape(-1,1))

#Ajustar la regresion con el datset
from sklearn.svm import SVR
regression = SVR(kernel="rbf")
regression.fit(X, y)

#Prediccion de nuestros modelos
transform = sc_X.transform([[6.5]])
hola = regression.predict(transform)
y_pred = sc_y.inverse_transform([hola])

#Visualizacon de los resultados del modelo polinomico
X_grid = np.arange(min(X), max(X), 0.1)
X_grid = X_grid.reshape(len(X_grid), 1)
plt.scatter(sc_X.transform(X), sc_y.inverse_transform(y), color = "red")
plt.plot(X_grid, regression.predict(X_grid), color = "blue")
plt.title("Modelo de regresion SVR ")
plt.xlabel("Posicion del empleado")
plt.ylabel("Sueldo en $")
plt.show()