from langchain_huggingface import HuggingFaceEndpoint
import os
from dotenv import load_dotenv

load_dotenv()
token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

llm = HuggingFaceEndpoint(
    endpoint_url="https://api-inference.huggingface.co/models/google/flan-t5-base",
    task="text2text-generation",
    huggingfacehub_api_token=token,
    temperature=0.7,
    max_new_tokens=512
)

res = llm.invoke({"input": "Hello, how are you?"})
print(res)
