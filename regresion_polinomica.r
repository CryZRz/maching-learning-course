#Plantilla para el preprocesado de datos

#Importar el dataset
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 6 - Polynomial Regression/Python/Position_Salaries.csv"

dataset = read.csv(path)
dataset = dataset[,2:3]

#Dividir los datos en conjunto de entreamiento y  conjunto de test
#install.packages("caTools")
#library(caTools)
#set.seed(123)
#split = sample.split(dataset$Purchased, SplitRatio = 0.8)

trainning_set = subset(dataset, split == TRUE)
testing_set = subset(dataset, split == FALSE)

#Escalado de valores
#trainning_set[,2:3] = scale(trainning_set[,2:3])
#testing_set[,2:3] = scale(testing_set[,2:3])

#Ajustar modelo de regresion lineal con el conjuto de datos
lin_reg = lm(formula = Salary ~ ., data = dataset)


#Ajustar modelo de regresion polonomica con el conjunto de datos
dataset$Level2 = dataset$Level^2
dataset$Level3 = dataset$Level^3
dataset$Level4 = dataset$Level^4
dataset$Level5 = dataset$Level^5
ploy_reg = lm(formula = Salary ~ ., data = dataset)

#Visualizacion del modelo lineal
library(ggplot2)
x_grid = seq(min(dataset$Level), max(dataset$Level), 0.1)
ggplot()+
  geom_point(aes(x= dataset$Level, y= dataset$Salary ), color = "red")+
  geom_line(aes(x = dataset$Level, y = predict(lin_reg, newdata = dataset)), color = "blue")+
  ggtitle("Prediccion lineal del sueldo en funcion del nivel del empleado")+
  xlab("Nivel del empleado")+
  ylab("Sueldo en $")


#Visualizacion del modelo polinomico
ggplot()+
  geom_point(aes(x= dataset$Level, y= dataset$Salary ), color = "red")+
  geom_line(aes(x = x_grid, y = predict(ploy_reg, newdata = data.frame(
    Level = x_grid,
    Level2 = x_grid^2,
    Level3 = x_grid^3,
    Level4 = x_grid^4,
    Level5 = x_grid^5
  ))), color = "blue")+
  ggtitle("Prediccion lineal del sueldo en funcion del nivel del empleado")+
  xlab("Nivel del empleado")+
  ylab("Sueldo en $") 

#Prediccion de nuevos resultados con regresion lineal
y_pred = predict(lin_reg, newdata = data.frame(Level = 6.5))

#Prediccion de nuevos resultados con regresion polinomica
y_pred2 = predict(ploy_reg, newdata = data.frame(Level = 6.5, Level2 = 6.5^2, Level3 = 6.5^3, Level4 = 6.5^4, Level5 = 6.5^5))