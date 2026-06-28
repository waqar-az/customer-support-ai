import logging

from openai import OpenAI

from app.config.settings import settings

logger = logging.getLogger("customer_support_ai.llm")
client = OpenAI(api_key=settings.openai_api_key)


def get_gpt_reply(message: str) -> str:
    logger.info("Sending message to OpenAI: %s", message)
    response = client.chat.completions.create(
        model=settings.openai_model,
        messages=[{"role": "user", "content": message}],
        temperature=settings.temperature,
    )
    reply = response.choices[0].message.content.strip()
    logger.info("Received reply from OpenAI")
    return reply
