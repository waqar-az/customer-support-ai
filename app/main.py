import logging

from fastapi import FastAPI
from pydantic import BaseModel

from app.services.llm_service import get_gpt_reply
import uvicorn


logger = logging.getLogger("customer_support_ai")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI()


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    logger.info("Received chat request: %s", request.message)
    reply = get_gpt_reply(request.message)
    logger.info("Returning chat response: %s", reply)
    return ChatResponse(reply=reply)


async def __main__():

    uvicorn.run(app, host="localhost", port=8000)
