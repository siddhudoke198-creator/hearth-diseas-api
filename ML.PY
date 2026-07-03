import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

df=pd.read_csv("heart_disease_uci.csv")

print(df.columns)

df=df.drop("id",axis=1)

df=pd.get_dummies(df,drop_first=True)
df=df.fillna(df.mean(numeric_only=True))

target=df.columns[-1]
X=df.drop(target,axis=1)
y=df[target]


# y = (y > 0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))


joblib.dump(model, "heart_model.joblib")

print("Model Saved!")

prediction = model.predict(X_test.iloc[[0]])

if prediction[0] == 1:
    print("Heart Disease")
else:
    print("No Heart Disease")