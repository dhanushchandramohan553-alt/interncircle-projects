import joblib
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

df = sns.load_dataset("titanic")[["survived", "pclass", "sex", "age", "fare"]].dropna()
df["sex"] = (df["sex"] == "female").astype(int)
X, y = df.drop(columns="survived"), df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
print("Accuracy:", round(model.score(X_test, y_test), 3))
print("Average survival:", round(y.mean(), 3))
print(df.groupby("pclass")["fare"].median())
joblib.dump(model, "model.joblib")
