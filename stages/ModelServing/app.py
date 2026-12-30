"""本地教学 API。只在启动时加载一次模型，不会把用户选择写回训练集。"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from stages.ModelServing.model import Recommender
from stages.common import STAGES


@asynccontextmanager
async def lifespan(app):
    app.state.recommender = Recommender()
    yield


app = FastAPI(title="电影推荐实验室", lifespan=lifespan)
WEB = STAGES / "Demo" / "web"
app.mount("/static", StaticFiles(directory=WEB), name="static")


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: int = Field(1, ge=1)
    favorites: list[int] | None = Field(None, max_length=20)
    relevance: float = Field(0.92, ge=0, le=1)
    mode: Literal["fusion", "ItemCF", "YoutubeDNN", "Next", "Popular"] = "fusion"


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "movies": len(app.state.recommender.catalog)}


@app.get("/catalog")
def catalog():
    return app.state.recommender.catalog


@app.post("/recommend")
def recommend(request: Request):
    try:
        return app.state.recommender.recommend(**request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
