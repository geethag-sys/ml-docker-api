import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def main() -> None:
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    artifact = {
        "model": model,
        "target_names": iris.target_names.tolist(),
    }
    joblib.dump(artifact, "model.joblib")
    print(f"Saved model.joblib (test accuracy: {accuracy:.2f})")


if __name__ == "__main__":
    main()

