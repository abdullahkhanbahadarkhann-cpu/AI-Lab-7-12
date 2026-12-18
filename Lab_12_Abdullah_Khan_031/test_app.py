from app import app, FEATURES
from pathlib import Path

def main():
    cases = [
        ([5.1,3.5,1.4,.2], "Predicted species: setosa"),
        ([6.5,3.0,5.5,1.8], "Predicted species: virginica"),
        (["abc",3.0,5.5,1.8], "Enter four finite, positive measurements"),
    ]
    with app.test_client() as client:
        assert client.get("/").status_code == 200
        print("GET /: 200 OK")
        for values, expected in cases:
            response = client.post("/", data=dict(zip(FEATURES, values)))
            assert response.status_code == 200
            assert expected in response.get_data(as_text=True)
            print(f"PASS: {values} -> {expected} (HTTP {response.status_code})")
    print("All three POST tests passed.")

if __name__ == "__main__":
    main()
