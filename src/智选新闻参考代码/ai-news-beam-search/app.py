import uvicorn
from common import Config
from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from models_def import ClassifyModel, CustomSummarizeModel

classify_model = ClassifyModel(Config.BART_PATH, Config.CATEGORY_LIST)
classify_model.load_params("finetuned/classify.pt")

summarize_model = CustomSummarizeModel(Config.BART_PATH)
summarize_model.load_params("finetuned/summarize.pt")

app = FastAPI(debug=True)
app.mount("/static", StaticFiles(directory="templates"), name="static")


# 请求体模型
class NewsClassifySummarizeRequest(BaseModel):
    content: str = Field(..., example="新闻内容")


# 响应体模型
class NewsClassifySummarizeResponse(BaseModel):
    category: str = Field(..., example="分类")
    summary: str = Field(..., example="摘要")


@app.get("/")
async def homepage():
    return FileResponse("templates/index.html")


@app.post("/news_classify_summarize")
async def submit(
    request: NewsClassifySummarizeRequest,
) -> NewsClassifySummarizeResponse:
    content = request.content
    category = classify_model.predict(content)
    summary = summarize_model.predict(content)
    return NewsClassifySummarizeResponse(category=category, summary=summary)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8089)
