#Algoritmo Apriori

#Preprocesado de datos
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 5 - Association Rule Learning/Section 28 - Apriori/Market_Basket_Optimisation.csv"
dataset = read.csv(path, header = FALSE)

#Install packages
#install.packages("arules")
library(arules)
dataset = read.transactions(path, sep = ",", rm.duplicates = TRUE)

summary(dataset)
itemFrequencyPlot(dataset, topN = 10)

#Entrenar algoritmo Apriori con el dataset
rules = apriori(dataset, parameter = list(support = 0.004, confidence = 0.2))

#Visualizacion de los resultados
inspect(sort(rules, by="lift")[1:10])


library(arulesViz)
install.packages("arulesViz")
plot(rules, method = "graph", engine = "htmlwidget")