from openai import OpenAI
from configs.settings import GROQ_API_KEY
from utils.retry import retry_decorator
from utils.logger import logger

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

@retry_decorator
def call_groq(model, prompt, temperature=0.1, timeout=180):

    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    content = response.choices[0].message.content

    logger.info(f"Groq response success | model={model}")

    return content