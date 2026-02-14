#Arbol de regresion

#Importar el dataset
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 8 - Decision Tree Regression/Python/Position_Salaries.csv"

dataset = read.csv(path)
dataset = dataset[,2:3]

#Dividir los datos en conjunto de entreamiento y  conjunto de test
#install.packages("caTools")
#library(caTools)
#set.seed(123)
#split = sample.split(dataset$Purchased, SplitRatio = 0.8)
#trainning_set = subset(dataset, split == TRUE)
#testing_set = subset(dataset, split == FALSE)

#Escalado de valores
#trainning_set[,2:3] = scale(trainning_set[,2:3])
#testing_set[,2:3] = scale(testing_set[,2:3])


#Crear nuestra regresion aqui
library(rpart)
regression = rpart(formula = Salary ~ Level, data = dataset, control = rpart.control(minsplit = 1))


#Prediccion de nuevos resultados con regresion 
y_pred = predict(regression, newdata = data.frame(Level = 1))


#Visualizacion del modelo de regresion
library(ggplot2)
x_grid = seq(min(dataset$Level), max(dataset$Level), 0.1)
ggplot()+
  geom_point(aes(x= dataset$Level, y= dataset$Salary ), color = "red")+
  geom_line(aes(x = x_grid, y = predict(regression, newdata = data.frame(Level = x_grid))), color = "blue")+
  ggtitle("Prediccion con arbol de desicion")+
  xlab("Nivel del empleado")+
  ylab("Sueldo en $")
