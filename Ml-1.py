import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import FunctionTransformer,StandardScaler,OneHotEncoder,MinMaxScaler,OrdinalEncoder,PolynomialFeatures
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.compose import ColumnTransformer,TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
"""no NUll data filed in this dataset

"""
epsilon = 1e-7

def loadDataSetCSV(path:str) ->pd.DataFrame:
    return pd.read_csv(path)
def DollarTypeSetting(data:pd.DataFrame )->pd.DataFrame:
    return data.squeeze().str.replace(r'[$,]| \.\d*','',regex=True).astype(float)
def logWithEpsilon(data:pd.Series)->pd.Series:
    return np.log(data+epsilon)
def logInversceEpailon(data:pd.Series)->pd.Series:
    return np.exp(data)-epsilon
def BoxBining(data:pd.DataFrame)->pd.DataFrame:
    return pd.cut(data.squeeze(),bins=[-np.inf,-4.0,-3.0,-2.0,-1.5,-1,-0.5,0,0.5,0.75,1,1.25,1.5,2.0],labels=[1,2,3,4,5,6,7,8,9,10,11,12,13]).to_frame()
DollarSetter = FunctionTransformer(DollarTypeSetting,validate=False)
logTransform = FunctionTransformer(logWithEpsilon,inverse_func=np.exp)

chocolate_sales = loadDataSetCSV("dataSet/Chocolate Sales (2).csv")
Scaling = StandardScaler()
Scaling2 = MinMaxScaler()
chocolate_sales["Amount"] = DollarTypeSetting(chocolate_sales["Amount"])





print(type(chocolate_sales["Sales Person"]))
real_chocolate_sales :pd.DataFrame =  chocolate_sales.drop(columns=['Sales Person','Date'])
real_chocolate_sales["Amount_Box_Ratio"] = chocolate_sales["Amount"]/(chocolate_sales["Boxes Shipped"]+epsilon)
train:pd.DataFrame
test :pd.DataFrame

train, test = train_test_split(real_chocolate_sales)
train_Amount = train["Amount"].copy()
train_label = train["Amount_Box_Ratio"].copy()
train = train.drop(columns=["Amount","Amount_Box_Ratio"])
print(train.info())


num_attributes = ["Boxes Shipped"]
cat_attributes = ["Country","Product"]
Dollar_attributes = ["Amount"]

num_pipeline = make_pipeline(logTransform,StandardScaler())
cat_pipline = make_pipeline(OneHotEncoder(handle_unknown="ignore",sparse_output=False))
Dollar_pipline = make_pipeline(FunctionTransformer(DollarTypeSetting,validate=False))
BoxPipeline = make_pipeline(
    FunctionTransformer(logWithEpsilon,inverse_func=logInversceEpailon),
    StandardScaler(),
    FunctionTransformer(BoxBining,validate=False),
    OneHotEncoder(sparse_output=False)
)

Preprocess = ColumnTransformer([
    ("num",num_pipeline,num_attributes),
    # ("BoxBin",BoxPipeline,["Boxes Shipped"]),
    ("Cat",cat_pipline,cat_attributes),
])

model = TransformedTargetRegressor(
    regressor=Pipeline(
        [
            ("prep",Preprocess),
            ("rf",RandomForestRegressor())
        ]
    ),
    func=logWithEpsilon,
    inverse_func=logInversceEpailon
)
 


Preprocess.set_output(transform="pandas")
model.fit(train,train_label)

predict = model.predict(train)
cross_val = -cross_val_score(model,train,train_label,scoring="neg_root_mean_squared_error",cv=20)
Predict_real =predict*(train["Boxes Shipped"]+epsilon)

print(model.score(train,train_label))
print(model.score(test,test["Amount_Box_Ratio"]))
print()
print(predict[:4])
print(train_label[:4])
print(root_mean_squared_error(train_Amount,Predict_real))
print(pd.Series(cross_val).describe())
real_chocolate_sales.hist(bins=50)
show = pd.DataFrame({"Prediction":Predict_real,"real":train_Amount.to_numpy()})
show.hist(bins=50)
print(show.head())
plt.show()