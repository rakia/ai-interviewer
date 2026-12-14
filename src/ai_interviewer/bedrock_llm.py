# src/ai_interviewer/bedrock_llm.py

import os
from langchain_aws import ChatBedrockConverse

def make_bedrock_llm(temperature: float = 0.7) -> ChatBedrockConverse:
    """Create a Bedrock LLM authenticated via the runtime IAM role (no API key)."""
    return ChatBedrockConverse(

        model_id=os.environ.get("BEDROCK_MODEL_ID", "eu.amazon.nova-lite-v1:0"),
        region_name=os.environ.get("AWS_REGION", "eu-north-1"),
        temperature=temperature,
    )
