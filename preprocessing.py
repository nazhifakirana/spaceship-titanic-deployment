import pandas as pd
from sklearn.preprocessing import LabelEncoder

encoders = {}

def feature_engineering(df):

    df = df.copy()

    df[['Deck','Cabin_num','Side']] = df['Cabin'].str.split('/', expand=True)
    df['Cabin_num'] = pd.to_numeric(df['Cabin_num'], errors='coerce')

    df['Group'] = df['PassengerId'].str.split('_').str[0]
    df['Group_size'] = df.groupby('Group')['Group'].transform('count')
    df['Solo'] = (df['Group_size'] == 1).astype(int)

    df['LastName'] = df['Name'].str.split().str[-1]
    df['Family_size'] = df.groupby('LastName')['LastName'].transform('count')

    spending_cols = ['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']

    df['TotalSpending'] = df[spending_cols].sum(axis=1)
    df['HasSpending'] = (df['TotalSpending'] > 0).astype(int)
    df['NoSpending'] = (df['TotalSpending'] == 0).astype(int)

    for col in spending_cols:
        df[f'{col}_ratio'] = df[col] / (df['TotalSpending'] + 1)

    df['Age_group'] = pd.cut(
        df['Age'],
        bins=[0,12,18,30,50,100],
        labels=['Child','Teen','Young_Adult','Adult','Senior']
    ).astype(str)

    df['Age_missing'] = df['Age'].isna().astype(int)
    df['CryoSleep_missing'] = df['CryoSleep'].isna().astype(int)

    return df


def preprocess_data(df, is_train=True):

    global encoders

    df = df.copy()

    categorical_features = [
        'HomePlanet','CryoSleep','Destination','VIP','Deck','Side','Age_group'
    ]

    numerical_features = [
        'Age','RoomService','FoodCourt','ShoppingMall','Spa','VRDeck',
        'Cabin_num','Group_size','Solo','Family_size','TotalSpending',
        'HasSpending','NoSpending','Age_missing','CryoSleep_missing'
    ] + [col for col in df.columns if '_ratio' in col]

    for col in categorical_features:
        df[col] = df[col].fillna('Unknown').astype(str)

    for col in numerical_features:
        df[col] = df[col].fillna(df[col].median())

    for col in categorical_features:

        if is_train:

            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le

        else:

            le = encoders[col]

            df[col] = df[col].apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )

            df[col] = le.transform(df[col])

    feature_columns = categorical_features + numerical_features
    X = df[feature_columns]

    if is_train:

        y = df['Transported'].astype(int)

        return X, y, feature_columns

    else:

        return X, feature_columns