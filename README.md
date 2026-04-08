# 🧩 Segmentation Clients — Clustering K-Means

**Source :** [Kaggle — Customer Segmentation Data for Marketing Analysis](https://www.kaggle.com/datasets/fahmidachowdhury/customer-segmentation-data-for-marketing-analysis)  
**Dataset :** 1 000 clients · 9 variables · Données comportementales & démographiques

---

## Ce que ce projet démontre

- Pipeline ML complet : EDA → preprocessing → choix du k optimal → clustering → interprétation métier
- Capacité à traduire un résultat statistique en recommandation marketing actionnable
- Visualisations avancées : distributions, corrélation, scatter PCA, heatmap, radar charts

---

## Structure

```
projet-python-segmentation/
├── customer_segmentation_data.csv
├── customer_segmentation_kmeans.ipynb
├── outputs/
│   ├── 01_distributions.png
│   ├── 02_correlation_matrix.png
│   ├── 03_categorical.png
│   ├── 04_optimal_k.png
│   ├── 05_pca_clusters.png
│   ├── 06_heatmap_profils.png
│   ├── 07_radar_segments.png
│   └── 08_categories_by_segment.png
└── README.md
```

---

## Méthodologie

```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# Normalisation (nécessaire : income 30k-150k vs spending_score 1-100)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

# Choix du k optimal — méthode du coude + score de silhouette
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    score = silhouette_score(X_scaled, km.fit_predict(X_scaled))

# Clustering final (k=6, silhouette=0.138)
kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

# Visualisation PCA 2D
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)  # 36.2% de variance expliquée
```

---

## Résultats réels

| Segment | Profil | Nb clients | CA moyen | Taux churn |
|---------|--------|-----------|---------|------------|
| VIP Haute Valeur | Income > 110k · fort spending | 169 | Le + élevé | 24.5% |
| Aisés Économes | Income élevé · spending faible | 165 | Élevé | 22.6% |
| Jeunes Hyper-actifs | < 35 ans · fréquence > 36/an | 187 | Faible | 26.5% |
| Jeunes Gros Paniers | < 35 ans · last purchase > 660€ | 143 | Moyen+ | 24.4% |
| Réguliers Premium | Fréquents · montants élevés | 171 | Élevé | 25.7% |
| Occasionnels | Faible fréquence · faible spending | 165 | Le + faible | 24.5% |

**PCA :** 36.2% de variance expliquée sur 2 composantes  
**k optimal :** 6 clusters (silhouette score = 0.138)

---

## Stack

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-visualisation-blue)
