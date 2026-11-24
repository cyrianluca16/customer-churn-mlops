# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 09:06:20 2026

@author: grabe
"""

import pandas as pd
import warnings
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import numpy as np


def print_info(dataset):
    print(dataset.info())
    print(dataset.select_dtypes(include=['object', 'string', 'int', 'float', 'bool']).isnull().sum())

def categorical_features(dataset):
    str_col = dataset.select_dtypes(include='str').columns
    label_encoder = LabelEncoder()
    for col in str_col:
        dataset[col] = label_encoder.fit_transform(dataset[col])
    return dataset

def main():
    dataset=pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn-selected-columns.csv')
    categorical_features(dataset)
    print_info(dataset)
    
    return dataset
    
if __name__ == "__main__":
    
    main()
    
