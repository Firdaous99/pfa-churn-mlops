import pandas as pd

# Chargement des données dans df dataframe
df = pd.read_csv("data/raw/telco_churn.csv")

print("Shape:", df.shape) #nb de lignes et colonnes
print("\nTypes de colonnes:")
print(df.dtypes)
print("\nValeurs manquantes:") #vide
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nDoublons:", df.duplicated().sum())
print("\nDistribution de Churn:") #combien de clients partent (Yes) , restent (No) 
print(df['Churn'].value_counts(normalize=True))

# TotalCharges est souvent du texte à cause de valeurs vides
non_numeric = df[pd.to_numeric(df['TotalCharges'], errors='coerce').isnull()]
print("\nLignes TotalCharges non convertibles:", len(non_numeric))
print(non_numeric[['customerID', 'tenure', 'TotalCharges']].head())