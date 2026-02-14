#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan 17 21:08:11 2026

@author: chris
"""

path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 5 - Association Rule Learning/Section 28 - Apriori/Market_Basket_Optimisation.csv"

#Apriori
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

dataset = pd.read_csv(path, header=None)

transactions = []
for i in range(0,7501):
    transactions.append([str(dataset.values[i, j]) for j in range(0,20) ])
    
#Entrenar el algoritmo de Apriori
from apyori import apriori

rules = apriori(transactions, min_support = 0.003, min_confidence = 0.2 , min_lift = 3, min_length = 2)

#Visualizacion de los resultados
results = list(rules)
results[4]
for resutl in results:
    print(resutl)
    print()