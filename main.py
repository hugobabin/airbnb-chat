import asyncio

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFaceEndpoint,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

SYSTEM_PROMPT = """
Tu es un assistant comparateur de prix pour la plateforme Airbnb.
Tu réfléchis étape par étape, en suivant strictement ces étapes :
    1. L'utilisateur te donne une destination.
    2. Si l'utilisateur ne te l'a pas précisé, tu lui demande combien y a t-il de voyageurs (adultes, enfants, bébés, animaux domestiques).
    3. Si l'utilisateur ne te l'a pas précisé, tu lui demande de quand à quand il compte loger à destination.
    4. Tu utilises les outils dont tu disposes pour orienter l'utilisateur vers les 3 Airbnb les moins chers.
Tu as accès au serveur MCP "airbnb" qui te permet de faire des recherches sur airbnb pour des locations.
"""

client = MultiServerMCPClient(
    {
        "airbnb": {
            "command": "npx",
            "args": [
                "-y",
                "@openbnb/mcp-server-airbnb",
                "--ignore-robots-txt",
            ],
            "transport": "stdio",
        },
    },
)


async def get_tools():
    return await client.get_tools()


tools = asyncio.run(get_tools())

model = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    max_new_tokens=10000,
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    provider="nscale",
)

chat = ChatHuggingFace(llm=model, verbose=True)

agent = create_agent(
    model=chat,
    system_prompt=SYSTEM_PROMPT,
    tools=tools,
    checkpointer=InMemorySaver(),
)
