import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from pathlib import Path

ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT/"data"/"loan_approval_dataset_simulated.csv")
y=(df["loan_status"].str.strip()=="Approved").astype(int)
X=df.drop(columns=["loan_id","loan_status"])
num=X.select_dtypes(include="number").columns.tolist()
cat=X.select_dtypes(exclude="number").columns.tolist()
pre=ColumnTransformer([
 ("num",Pipeline([("imputer",SimpleImputer(strategy="median"))]),num),
 ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat)
])
model=Pipeline([("preprocess",pre),("classifier",XGBClassifier(n_estimators=280,max_depth=4,learning_rate=.045,subsample=.9,colsample_bytree=.9,reg_lambda=2,eval_metric="logloss",random_state=42,n_jobs=4))])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
model.fit(Xtr,ytr)
joblib.dump({"pipeline":model,"model_name":"XGBoost","features":X.columns.tolist(),"threshold":.5,"synthetic_data":True},ROOT/"models"/"loan_approval_model.joblib")
print("Model saved. Test ROC-AUC:",__import__("sklearn.metrics").metrics.roc_auc_score(yte,model.predict_proba(Xte)[:,1]))
