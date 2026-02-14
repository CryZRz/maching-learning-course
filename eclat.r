#Algoritmo de eclat
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 5 - Association Rule Learning/Section 28 - Apriori/Market_Basket_Optimisation.csv"
dataset = read.csv(path, header = FALSE)

#Install packages
#install.packages("arules")
library(arules)
dataset = read.transactions(path, sep = ",", rm.duplicates = TRUE)

summary(dataset)
itemFrequencyPlot(dataset, topN = 10)

#Entrenar algoritmo Eclat con el dataset
rules = eclat(dataset, parameter = list(support = 0.003, minlen = 2))

#Visualizacion de los resultados
inspect(sort(rules, by="support")[1:10])

