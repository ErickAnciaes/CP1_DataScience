import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#link do dataset https://www.kaggle.com/datasets/syedaeman2212/airline-ticket-prices-dataset/data

file_path = "airline_ticket_prices_dataset.csv"

#Explicar Dataset

df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "syedaeman2212/airline-ticket-prices-dataset",
  file_path,
)

print("First 5 records:", df.head())
print(df.info())

print(df.isnull().mean()*100)

df = df.dropna()

def moda_media_mediana():

    # Média
    media_preco = df["Price_USD"].mean()
    media_dias_antes_viagem = df["Days_Before_Departure"].mean()

    print(f"A media dos preços é: ${media_preco:.2f}")
    print(f"A média de quantos dias antes as pessoas compram a passagem antes da viagem é: {media_dias_antes_viagem:.2f}\n ")

    # Mediana
    mediana_preco = df["Price_USD"].median()
    mediana_dias_antes_viagem = df["Days_Before_Departure"].median()

    print(f"A mediana dos preços é: ${mediana_preco:.2f}")
    print(f"A médiana de quantos dias antes as pessoas compram a passagem antes da viagem é: {mediana_dias_antes_viagem:.2f}\n")

    # Moda
    moda_preco = df["Price_USD"].mode()[0]
    moda_dias_antes_viagem = df["Days_Before_Departure"].mode()[0]

    print(f"A moda dos preços é: ${moda_preco:.2f}")
    print(f"A moda de quantos dias antes as pessoas compram a passagem antes da viagem é: {moda_dias_antes_viagem:.2f}\n")


mostrar_mmm = moda_media_mediana()


def variancia_e_desvio_padrao():
    # Variância Amostral
    variancia_preco = df['Price_USD'].var()
    variancia_dias_antes_viagem = df["Days_Before_Departure"].var()

    print(f"A variância amostral dos preços é : ${variancia_preco:.2f}")
    print(f"A variância amostral de quantos dias antes as pessoas compram a passagem antes da viagem é: {variancia_dias_antes_viagem:.2f}\n")

    # Desvio Padrão Amostral
    desvio_padrao_preco = df['Price_USD'].std()
    desvio_padrao_dias_antes_viagem = df["Days_Before_Departure"].std()

    print(f"O desvio padrão dos preços é : ${desvio_padrao_preco:.2f}")
    print(f"O desvio padrão de quantos dias antes as pessoas compram a passagem antes da viagem é: {desvio_padrao_preco:.2f}\n")


mostrar_v_p = variancia_e_desvio_padrao()

#Explicar tipico e prevísivel

def histograma():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(df["Price_USD"], bins="auto", edgecolor='white', color = 'orange')
    axes[0].set_title("Preço")
    axes[0].set_xlabel("Preço")
    axes[0].set_ylabel("Frequência")
    axes[1].hist(df["Distance_km"], bins="auto", edgecolor='white', color = 'orange')
    axes[1].set_title("Distância em km")
    axes[1].set_xlabel("Distancia em km")
    axes[1].set_ylabel("Frequência")
    plt.tight_layout()
    plt.show()
    #print("Preço - média:", np.mean(df["Price_USD"]))
    #print("Preço - mediana:", np.median(df["Price_USD"]))
    #print("Distância em km - média:", np.mean(df["Distance_km"]))
    #print("Distância em km- mediana:", np.median(df["Distance_km"]))


mostrar_hist = histograma()

# Responder as perguntas


def correlacao():
    plt.scatter(df["Price_USD"], df["Distance_km"], color='lightgreen')
    plt.title("correlação dos preços em dólares com a distância dos voos em kms")
    plt.xlabel("Preço")
    plt.ylabel("Distância")
    plt.show()

mostrar_correlacao = correlacao()

# Fazer relatório 5 linhas
def iqr(series):
    s = series.dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    mask = (series < low) | (series > high)
    
    return mask, low, high

variavel = "Price_USD"
mask, low, high = iqr(df[variavel])
print(f"{variavel} | limites IQR: [{low:.3f}, {high:.3f}]")
print(f"Outliers: {mask.sum()} de {len(mask)}")


#boxplot com os outliers

def boxplot_com_outliers(df,variavel):
    x = df[variavel].dropna().values
    plt.figure(figsize=(10,4))
    plt.boxplot(x, vert=True)
    plt.ylabel("Preço em dólares")
    plt.title(f"Boxplot: {variavel}")
    plt.tight_layout()
    plt.ylim(0,10000)
    plt.show()

mostrar_boxplot_com_out = boxplot_com_outliers(df, "Price_USD")

#boxplot sem os outliers
#Ta com um outlier ainda nao sei porque

def boxplot_sem_outliers(df,variavel):
    mask, low, high = iqr(df[variavel])
    df_limpo = df[~mask]

    plt.figure(figsize=(10, 5))
    plt.boxplot(df_limpo[variavel].dropna())
    plt.title(f"Boxplot sem os outliers: {variavel}")
    plt.ylabel("Valores")
    plt.ylim(0, 8000)
    plt.show()

 
mostrar_boxplot_sem_out = boxplot_sem_outliers(df,"Price_USD")








