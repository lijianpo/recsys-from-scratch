"""验证页面资源以及演示页面依赖的两个重排边界。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient

from stages.ModelServing.app import app


def main():
    with TestClient(app) as client:
        assert "选片室" in client.get("/").text
        for resource in ["app.js", "style.css"]:
            assert client.get("/static/" + resource).status_code == 200
        for relevance in [0, 1]:
            body = {"user_id": 1, "favorites": [1, 260, 318], "relevance": relevance}
            result = client.post("/recommend", json=body).json()
            if relevance == 1:
                assert [row["final_rank"] for row in result["movies"][:20]] == list(range(1, 21))
            print(
                f"λ={relevance}  精排多样性 {result['before']:.3f}  重排多样性 {result['after']:.3f}"
            )


if __name__ == "__main__":
    main()
