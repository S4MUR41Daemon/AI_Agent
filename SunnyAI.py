import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

# ¡La consola ha hablado! Ahora usamos 'create_agent'
from langchain.agents import create_agent

# 1. Cargar entorno
load_dotenv()

# 2. Configuración del LLM
llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    temperature=0.7,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# 3. Herramientas
search = DuckDuckGoSearchRun()

@tool
def buscar_info_one_piece(query: str) -> str:
    """Busca en internet información actualizada sobre el mundo de One Piece (recompensas, personajes)."""
    return search.run(query)

tools = [buscar_info_one_piece]

# 4. Construcción del Agente (Sin parámetros conflictivos)
agent_executor = create_agent(
    model=llm, 
    tools=tools
)

# 5. ¡A navegar!
personalidad = "Eres un navegante experto del Grand Line. Responde siempre con jerga pirata y de forma entusiasta."
pregunta = "¿Cuál es la recompensa actual de Buggy el Payaso y por qué es tan alta?"

print("--- ¡EL SUNNY AI ESTÁ LEVANDO ANCLAS EN LA VERSIÓN 1.0! ---")
try:
    # Le pasamos la personalidad (system) y la pregunta (user) como un chat normal
    result = agent_executor.invoke({
        "messages": [
            ("system", personalidad),
            ("user", pregunta)
        ]
    })
    
    print("\n--- RESPUESTA FINAL ---")
    # LangGraph guarda todo el historial en 'messages', extraemos el último
    print(result["messages"][-1].content)
    
except Exception as e:
    print(f"\n¡Tormenta a la vista! Error: {e}")