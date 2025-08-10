########################################################


#Required packages
###########################################################

import pandas as pd 
import numpy as numpy
import matplotlib as plt
from sklearn.metrics import (accuracy_score, confusion_matrix, roc_curve, auc, classification_report,)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib
from sklearn.linear_model import LogisticRegression 
from pathlib import Path 
from sklearn.preprocessing import StandardScaler

#######################################################################
#File Path
######################################################################

INPUT_PATH="diabetes.data"
OUTPUT_PATH="diabetes.csv"

#configuration details
ARTIFACTS = Path("artifacts_sample") 
ARTIFACTS.mkdir(exist_ok=True)
MODEL_PATH = ARTIFACTS / "diabetes.joblib"
RANDOM_STATE = 42 
TEST_SIZE = 0.2

######################################################################
#function_name=LoadData
#input=filepath
#output=dataframe

#####################################################################
def LoadData(file_path):
    df = pd.read_csv(file_path)
    print("Datasets gets loaded in memory succesfully")

    return df

######################################################################
#function_name=split_feature_target
#input=dataframe
#output=freatures and labels(x and Y)

#####################################################################


def split_feature_target(df):
    X = df.drop('Outcome',axis=1)
    Y = df["Outcome"]
    return X,Y 

s######################################################################
#function_name=split
#input=features and labels and size
#output=splited data in 4 parts

#####################################################################

def split(X,Y,size=0.2):
    return train_test_split(X,Y,test_size=size)



def main():
    ###LOAD data function call###
    data = LoadData("diabetes.csv")

    ###split_feature_target function call###
    Independent, Dependent = split_feature_target(data)

    ###split_feature_target call###
    X_train, X_test, Y_train, Y_test = split(Independent, Dependent, 0.2)
    print(X_train.shape)
    print(X_test.shape)
    print(Y_train.shape)
    print(Y_test.shape)


    ###pipeline creation
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000))

    ])


    # call for pipeline tasks
    pipe.fit(X_train, Y_train)
    Y_pred = pipe.predict(X_test)


    #calculating accuracy score
    print("Accuracy score: ",accuracy_score(Y_test, Y_pred))

    #preserving models
    joblib.dump(pipe,MODEL_PATH)
    


if __name__=="__main__":
    main()