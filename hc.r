#Clusterin Jerarquico

#Importar los datos del centro comercial
dataset = read.csv("/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 4 - Clustering/Section 25 - Hierarchical Clustering/Mall_Customers.csv")
X = dataset[,4:5]

#Utilizar el dendograma para encontrar le numero optimo de clusters
dendrogram = hclust(dist(X, method = "euclidean"), method = "ward.D")

plot(dendrogram, main = "Dendograma", xlab = "Clientes del centro comercial", ylab="Distancia euclidia")

#Ajustar el clusterin jerarquico a nuestro dataset
hc = hclust(dist(X, method = "euclidean"), method = "ward.D")

y_hc = cutree(hc, k=5)

#Visualizar los clusters
library(cluster)
clusplot(
  X, 
  y_hc, 
  lines = 0, 
  shade = TRUE, 
  color = TRUE, 
  labels = 2, 
  plotchar = FALSE, 
  span = TRUE, 
  main = "Clusterign de clientes", 
  xlab = "Ingresos anuelaes", 
  ylab = "Puntuacion del centro comercial"
)
