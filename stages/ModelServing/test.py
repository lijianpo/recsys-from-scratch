"""在进程内发真实 HTTP 请求，检查结果结构和输入校验。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient

from stages.ModelServing.app import app


def main():
    with TestClient(app) as client:
        assert client.get("/health").json()["movies"] == 3883
        assert len(client.get("/catalog").json()) == 3883
        for mode in ["fusion", "ItemCF", "Next", "YoutubeDNN", "Popular"]:
            response = client.post("/recommend", json={"favorites": [1, 260, 318], "mode": mode})
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["counts"] == [500, 100, 50, 20]
            rows = result["movies"]
            assert sorted(m["final_rank"] for m in rows if m["final_rank"]) == list(range(1, 21))
            assert len({m["id"] for m in rows}) == 50
            assert all(m["id"] not in [1, 260, 318] for m in rows)
            assert all(abs(sum(m["attention"]) - 1) < 1e-5 for m in rows)
            assert all(m["love"] <= m["like"] for m in rows)
            print(mode, "通过")
        for body in [{"favorites": []}, {}, {"user_id": 6040}]:
            assert client.post("/recommend", json=body).status_code == 200
        for bad in [
            {"user_id": 99999},
            {"favorites": [1, 1]},
            {"favorites": [-2]},
            {"relevance": 1.1},
            {"favorites": list(range(1, 22))},
            {"mode": "other"},
        ]:
            assert client.post("/recommend", json=bad).status_code == 422
        print("空历史、历史回放与输入校验通过")


if __name__ == "__main__":
    main()
