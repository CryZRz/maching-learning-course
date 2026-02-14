#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan  3 05:14:14 2026

@author: chris
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 4 - Simple Linear Regression/Python/Salary_Data.csv"

dataset = pd.read_csv(path)

X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, 3].values

#Dividir el dataset en conjunto de entramineto y conjunto de test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test =  train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0
)

from sklearn.preprocessing import StandardScaler
sc_X = StandardScaler()
X_train = sc_X.fit_transform(X_train)
X_test = sc_X.transform(X_test)