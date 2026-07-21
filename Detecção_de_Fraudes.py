#importando bibliotecas, apis e em seguida detectando fraudes em transações financeiras (proporção de fraudes em relação ao total de transações)
import pandas as pd

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

df = pd.read_csv(url)

print(df.head())

proporcao = df["Class"].value_counts(normalize=True)
print(proporcao)

#gerando features para o modelo de detecção de fraudes
#aplicar log para diminuir a diferença entre os valores e deixar mais equilibrado
import numpy as np

df["Amount_log"] = np.log1p(df["Amount"])

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])

#definir variaveis

from sklearn.model_selection import train_test_split

x = df.drop("Class", axis=1)
y = df["Class"]

x = x.replace([np.inf, -np.inf], np.nan)
x = x.fillna(x.mean())


x_train, x_test, y_train, y_test = train_test_split(x, y, stratify=y, test_size=0.3, random_state=42)

#logistic regression model

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

#metodo curva ROC (Receiver Operating Characteristic) e AUC (Area Under the Curve) para avaliar o desempenho do modelo de detecção de fraudes

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

y_probs = model.predict_proba(x_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_probs)

plt.plot(fpr, tpr)
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

print("AUC Score:", roc_auc_score(y_test, y_probs))

from sklearn.metrics import precision_recall_curve

precision, recall, _ = precision_recall_curve(y_test, y_probs)

plt.plot(recall, precision)
plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.show()

#balanceamento de dados
#undersampling e oversampling para lidar com o desbalanceamento de classes

#undersampling (reduzir a quantidade de exemplos da classe majoritária)
#fraudes = df[df["Class"] == 1]
#nao_fraudes = df[df["Class"] == 0].sample(len(fraudes), random_state=42)

#df_under = pd.concat([fraudes, nao_fraudes])

#oversampling (aumentar a quantidade de exemplos da classe minoritária)
#from imblearn.over_sampling import SMOTE

#smote = SMOTE()

#x_res, y_res = smote.fit_resample(x, y)

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier (
    n_estimators=50,
    max_depth=10,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42

)

rf.fit(x_train, y_train)

y_pred_rf = rf.predict(x_test)

print(classification_report(y_test, y_pred_rf))

#testando um pipeline
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

pipeline.fit(x_train, y_train)

y_pred_pipeline = pipeline.predict(x_test)

threshold = 0.3

y_pred_custon = (y_probs >= threshold).astype(int)

print(classification_report(y_test, y_pred_custon))


#modelo ExBostingclassifier (treina em sequencia, cada árvore corrige os erros da anterior, bom para dados desbalanceados)

from xgboost import XGBClassifier

xgb = XGBClassifier(
    scale_pos_weight=10,
    use_label_encoder=False,
    eval_metric="logloss",

)

xgb.fit(x_train, y_train)

y_pred_xgb = xgb.predict(x_test)
















