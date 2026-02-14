#SVR

#Importar el dataset
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 7 - Support Vector Regression (SVR)/Python/Position_Salaries.csv"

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


#Crear nuestra SVR
library(e1071)
regression = svm(formula = Salary ~ ., data = dataset, type = "eps-regression", kernel = "radial")

#Prediccion de nuevos resultados con SVR 
y_pred = predict(regression, newdata = data.frame(Level = 6))


#Visualizacion del modelo de SVR
#x_grid = seq(min(dataset$Level), max(dataset$Level), 0.1)
library(ggplot2)
ggplot()+
  geom_point(aes(x= dataset$Level, y= dataset$Salary ), color = "red")+
  geom_line(aes(x = dataset$Level, y = predict(regression, newdata = data.frame(Level = dataset$Level))), color = "blue")+
  ggtitle("Prediccion SVR")+
  xlab("Nivel del empleado")+
  ylab("Sueldo en $")
