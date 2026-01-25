import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import os
import seaborn as sns


|---Complessità bandiera per continente---|

symbol_cols = [
   "circles","crosses","saltires","quarters","sunstars",
   "crescent","triangle","icon","animate","text"
]


complexity = data["colours"] + data[symbol_cols].sum(axis=1)


pd.DataFrame({
   "Complessità": complexity,
   "Continente": data["continent"]
}).boxplot(column="Complessità", by="Continente")


plt.title("Complessità delle bandiere per continente")
plt.suptitle("")
plt.xlabel("Continente")
plt.ylabel("Complessità")
plt.show()




|---Continenti---|

colori = [
   "#32cd33",  # Nord America
   "#ff4500",  # Sud America
   "#1d90f6",  # Europa
   "#ffd802",  # Africa
   "#8a2ae4",  # Asia
   "#ff1493",  # Oceania
]


data["continent"].value_counts().loc[
   ["Nord America","Sud America","Europa","Africa","Asia","Oceania"]
].plot(kind="bar", color=colori)


plt.title("Numero di bandiere per continente")
plt.xlabel("Continente")
plt.ylabel("Numero di bandiere")
plt.show()




|---Colori---|

color_cols = ["red","green","blue","gold","white","black","orange"]
color_map = {
   c: c if c != "white" else "lightgray"
   for c in color_cols
}
# somma e ordinamento
freq = data[color_cols].sum().sort_values()


# lista di colori nello stesso ordine delle barre
bar_colors = [color_map[c] for c in freq.index]


freq.plot(kind="barh", color=bar_colors)


plt.title("Frequenza dei colori nelle bandiere")
plt.xlabel("Numero di bandiere")
plt.ylabel("Colore")
plt.show()




|---Distribuzione numero di colori---|

data.boxplot(column="colours", by="continent")


plt.title("Distribuzione del numero di colori per continente")
plt.suptitle("")
plt.xlabel("Continente")
plt.ylabel("Numero di colori")
plt.show()




|---Frequenza dei simboli---|

symbol_cols = [
   "circles","crosses","saltires","quarters","sunstars",
   "crescent","triangle","icon","animate","text"
]


symbol_labels = {
   "circles": "Cerchi",
   "crosses": "Croci",
   "saltires": "Croci diagonali",
   "quarters": "Riquadri",
   "sunstars": "Soli / Stelle",
   "crescent": "Mezzalune",
   "triangle": "Triangoli",
   "icon": "Icone",
   "animate": "Figure animate",
   "text": "Testo"
}


symbol_counts = data[symbol_cols].sum()
symbol_counts.index = [symbol_labels[c] for c in symbol_counts.index]


colors = [
   "#4f81bd", "#c0504d", "#9bbb59", "#8064a2", "#f79646",
   "#7f7f7f", "#92a9cf", "#d99694", "#a9d18e", "#b4a7d6"
]


plt.figure(figsize=(9, 6))


plt.barh(
   symbol_counts.index,
   symbol_counts.values,
   color=colors[:len(symbol_counts)]
)


plt.title("Frequenza dei simboli nelle bandiere")
plt.xlabel("Numero di bandiere")
plt.ylabel("Simbolo")


# valori numerici sulle barre
for i, v in enumerate(symbol_counts.values):
   plt.text(v + 0.5, i, str(int(v)), va="center")


plt.tight_layout()
plt.show()




|---Distribuzioni religioni---|

religion_map = {
   0: "Cattolica",
   1: "Altra Cristiana",
   2: "Musulmana",
   3: "Buddhista",
   4: "Induista",
   5: "Etica",
   6: "Altra",
   7: "Nessuna"
}


religion_counts = (
   data["religion"]
   .map(religion_map)
   .value_counts()
   .sort_values(ascending=True)
)


# colori distinti ma sobri
colors = [
   "#F075AE",
   "#4988C4", 
   "#F63049",
   "#B8DB80",
   "#9929EA",
   "#FF0087", 
   "#5DD3B6", 
   "#008BFF"  
]


plt.figure(figsize=(8, 6))
plt.barh(
   religion_counts.index,
   religion_counts.values,
   color=colors[:len(religion_counts)]
)


plt.title("Distribuzione delle religioni predominanti")
plt.xlabel("Numero di paesi")
plt.ylabel("Religione")


# valori sulle barre
for i, v in enumerate(religion_counts.values):
   plt.text(v + 0.5, i, str(v), va="center")


plt.tight_layout()
plt.show()




|---Clustering---|

features = [
   "landmass","zone","area","population",
   "bars","stripes","colours",
   "red","green","blue","gold","white","black","orange",
   "circles","crosses","saltires","quarters","sunstars",
   "crescent","triangle","icon","animate","text"
]


X = data[features]
X_scaled = StandardScaler().fit_transform(X)


kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
data["cluster"] = kmeans.fit_predict(X_scaled)


proj_2d = PCA(n_components=2).fit_transform(X_scaled)
data["x"] = proj_2d[:, 0]
data["y"] = proj_2d[:, 1]


palette = {
   0: "#8DA0CB",  # blu
   1: "#66C2A5",  # verde
   2: "#FC8D62",  # arancione
   3: "#E78AC3"   # rosa
}


sns.set(style="whitegrid")


plt.figure(figsize=(9,6))
sns.scatterplot(
   x="x", y="y",
   hue="cluster",
   data=data,
   palette=palette,
   s=80,
   alpha=0.85,
   edgecolor="gray"
)


plt.title("Cluster Generale (K=4)", fontsize=16)
plt.xlabel("Componente 1")
plt.ylabel("Componente 2")
plt.legend(title="Cluster")
plt.tight_layout()












