import logging

import openai

from app.config.settings import settings

logger = logging.getLogger("customer_support_ai.llm")
openai.api_key = settings.openai_api_key


def get_gpt_reply(message: str) -> str:
    logger.info("Sending message to OpenAI: %s", message)
    response = openai.ChatCompletion.create(
        model=settings.model_name,
        messages=[{"role": "user", "content": message}],
        temperature=0.7,
    )
    reply = response.choices[0].message["content"].strip()
    logger.info("Received reply from OpenAI")
    return reply
