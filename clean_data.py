# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 09:06:20 2026

@author: grabe
"""

import pandas as pd
import warnings
from sklearn.preprocessing import LabelEncoder,Normalizer
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def print_info(dataset):
    print(dataset.info())
    print(dataset.select_dtypes(include=['object', 'string', 'int', 'float', 'bool']).isnull().sum())

def categorical_features(dataset):
    str_col = dataset.select_dtypes(include='str').columns
    label_encoder = LabelEncoder()
    for col in str_col:
        dataset[col] = label_encoder.fit_transform(dataset[col])
    return dataset
def drop_col(dataset):
    dataset=dataset.drop(["customerID"],axis=1)
    return dataset

def str_to_float(df):
    #df = df.pd.to_numeric(["TotalCharges"], errors='coerce')
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df

def value_col(dataset):
    for col in dataset:
        print(dataset[col].value_counts())
        
def drop_line(df):
    df = df.dropna()
    return df
def boxplot(df):

    numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns

    plt.figure(figsize=(12, 6))

    for i, col in enumerate(numeric_columns):
        plt.subplot(1, len(numeric_columns), i + 1)
        sns.boxplot(y=df[col])
        plt.title(col)

    plt.tight_layout()
    plt.show()

def correlation_matrix(df):

    corr = df.corr()

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        center=0
    )

    plt.title("Matrice de corrélation")
    plt.tight_layout()
    plt.show()
    
    print("\nCorrélation avec Churn :")
    print(corr["Churn"].sort_values(ascending=False))
    selected_features = corr["Churn"][abs(corr["Churn"]) > 0.02].drop('Churn')
    return selected_features



def normaliser(df):
    nor=Normalizer()
    df=nor.fit_transform(df)
    return df

def separer(df):
    X=df.drop('Churn', axis=1)
    
    Y=df["Churn"]
    return X,Y

def best_feature(features,X):
    X_filtered = X[features.index]
    return X_filtered

def main():
    
    dataset=pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    
    #print_info(dataset)
    
    dataset=drop_col(dataset)
    
    dataset=str_to_float(dataset)
    
    value_col(dataset)
    
    dataset=drop_line(dataset)
    
    boxplot(dataset) # boite à moustache

    #print_info(dataset)
    
    dataset=categorical_features(dataset)
    
    #print_info(dataset)
    
    selected_features=correlation_matrix(dataset)
    
    
    
    X,Y=separer(dataset)
    
    X=best_feature(selected_features, X)
    
    X=normaliser(X)

    X = pd.DataFrame(X)

    Y = pd.DataFrame(Y)
    X.to_csv("X_Telco_customer.csv", index=False)
    Y.to_csv("Y_Telco_customer.csv", index=False)
    
    

if __name__ == "__main__":
    
   main()
    
