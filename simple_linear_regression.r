#Importar el dataset
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 4 - Simple Linear Regression/Python/Salary_Data.csv"

dataset = read.csv(path)

#Regresion lineal simple
dataset = read.csv(path)

library(caTools)
set.seed(123)
split = sample.split(dataset$Salary, SplitRatio = 2/3)

trainning_set = subset(dataset, split == TRUE)
testing_set = subset(dataset, split == FALSE)

#Escalado de valores
#trainning_set[,2:3] = scale(trainning_set[,2:3])
#testing_set[,2:3] = scale(testing_set[,2:3])

#Ajustar el modelo de regresion lineal simple con el conjunto de entrenamineto
regressor = lm(formula = Salary ~ YearsExperience, data= trainning_set )

#Predecir resultados con el conjunto de etrenamiento
y_pred = predict(regressor, newdata = testing_set)

library(ggplot2)
ggplot() + 
geom_point(aes(x = trainning_set$YearsExperience, y = trainning_set$Salary), colour= "red") +
geom_line(aes(x = trainning_set$YearsExperience, y = predict(regressor, newdata = trainning_set)), colour = "blue") +
ggtitle("Sueldo vs año de experiencia conjunto de entrenamiento")+
xlab("Años de experiencia")+
ylab("Sueldo en dolares")

#visualizar resultados con el conjunto de tresting
ggplot() + 
  geom_point(aes(x = testing_set$YearsExperience, y = testing_set$Salary), colour= "red") +
  geom_line(aes(x = trainning_set$YearsExperience, y = predict(regressor, newdata = trainning_set)), colour = "blue") +
  ggtitle("Sueldo vs año de experiencia conjunto de testing")+
  xlab("Años de experiencia")+
  ylab("Sueldo en dolares")
  
