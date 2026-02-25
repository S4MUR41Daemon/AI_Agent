"""
=============================================================
  AGENTE IA EXPERTO EN ONE PIECE 🏴‍☠️
  RAG + LangChain + DSPy + OpenRouter + Qdrant Local
  + API Real de One Piece
=============================================================
API usada: https://api-onepiece.com (gratuita, sin key)
Base de datos vectorial: Qdrant (local, sin cuenta)
=============================================================
"""

import os
import requests
from typing import List
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
#  ★ CONFIGURACIÓN ★
# ─────────────────────────────────────────────────────────────────────────────
OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODELO              = "mistralai/mistral-7b-instruct"

API_BASE            = "https://api.api-onepiece.com/v2"
QDRANT_PATH         = "./qdrant_onepiece"   # carpeta local donde se guardan los vectores
COLLECTION_NAME     = "onepiece"


# ─────────────────────────────────────────────────────────────────────────────
#  BLOQUE A: API de One Piece
# ─────────────────────────────────────────────────────────────────────────────
def llamar_api(endpoint: str):
    """Llama a la API de One Piece y devuelve los datos."""
    try:
        response = requests.get(f"{API_BASE}/{endpoint}", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        print(f"  ⚠️  Error en API: {e}")
        return None


def obtener_personajes() -> list:
    datos = llamar_api("characters/en")
    return datos if isinstance(datos, list) else []


def obtener_frutas() -> list:
    datos = llamar_api("fruits/en")
    return datos if isinstance(datos, list) else []


def obtener_sagas() -> list:
    datos = llamar_api("sagas/en")
    return datos if isinstance(datos, list) else []


def obtener_tripulaciones() -> list:
    datos = llamar_api("crews/en")
    return datos if isinstance(datos, list) else []


# ─────────────────────────────────────────────────────────────────────────────
#  BLOQUE B: RAG con QDRANT LOCAL
# ─────────────────────────────────────────────────────────────────────────────
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


def construir_documentos_desde_api() -> list:
    """Descarga datos de la API y los convierte en documentos de texto."""
    documentos = []

    print("  📡 Descargando personajes...")
    for p in obtener_personajes()[:50]:
        texto = f"Personaje: {p.get('name', '')}\n"
        if p.get('job'):         texto += f"Rol: {p['job']}\n"
        if p.get('bounty'):      texto += f"Bounty: {p['bounty']}\n"
        if p.get('status'):      texto += f"Estado: {p['status']}\n"
        if p.get('origin'):      texto += f"Origen: {p['origin']}\n"
        if p.get('crew'):        texto += f"Tripulación: {p['crew']}\n"
        if p.get('devil_fruit'): texto += f"Fruta del Diablo: {p['devil_fruit']}\n"
        if p.get('age'):         texto += f"Edad: {p['age']}\n"
        if p.get('height'):      texto += f"Altura: {p['height']}\n"
        documentos.append(texto)

    print("  📡 Descargando frutas del diablo...")
    for f in obtener_frutas():
        texto = f"Fruta del Diablo: {f.get('name', '')}\n"
        if f.get('type'):        texto += f"Tipo: {f['type']}\n"
        if f.get('owner'):       texto += f"Usuario: {f['owner']}\n"
        if f.get('description'): texto += f"Poder: {f['description']}\n"
        documentos.append(texto)

    print("  📡 Descargando sagas...")
    for s in obtener_sagas():
        texto = f"Saga: {s.get('title', '')}\n"
        if s.get('description'): texto += f"Descripción: {s['description']}\n"
        documentos.append(texto)

    print("  📡 Descargando tripulaciones...")
    for c in obtener_tripulaciones():
        texto = f"Tripulación: {c.get('name', '')}\n"
        if c.get('captain'):     texto += f"Capitán: {c['captain']}\n"
        if c.get('description'): texto += f"Info: {c['description']}\n"
        documentos.append(texto)

    return documentos


def crear_base_vectorial() -> QdrantVectorStore:
    """Crea la base vectorial con Qdrant local."""
    print("📚 Cargando datos desde la API de One Piece...")

    textos = construir_documentos_desde_api()

    # Datos de respaldo si la API falla
    if not textos:
        print("  ⚠️  API no disponible, usando datos de respaldo...")
        textos = [
            "Personaje: Monkey D. Luffy\nRol: Capitán\nBounty: 3.000.000.000\nFruta del Diablo: Gomu Gomu no Mi\nTripulación: Piratas del Sombrero de Paja",
            "Personaje: Roronoa Zoro\nRol: Espadachín\nBounty: 1.111.000.000\nTripulación: Piratas del Sombrero de Paja",
            "Fruta del Diablo: Mera Mera no Mi\nTipo: Logia\nUsuario: Portgas D. Ace\nPoder: Control del fuego",
            "Tripulación: Piratas del Sombrero de Paja\nCapitán: Monkey D. Luffy\nInfo: La tripulación protagonista de One Piece",
            "Saga: Marineford\nDescripción: Guerra entre piratas y marines para salvar a Ace. Muerte de Barba Blanca y Ace.",
        ]

    docs = [Document(page_content=t) for t in textos if t.strip()]
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
    )

    # Crear cliente Qdrant local (guarda en carpeta ./qdrant_onepiece)
    print("  🗄️  Iniciando Qdrant local...")
    client = QdrantClient(path=QDRANT_PATH)

    # Crear colección si no existe
    try:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
        )
        print(f"  ✅ Colección '{COLLECTION_NAME}' creada en Qdrant")
    except Exception:
        print(f"  ℹ️  Colección '{COLLECTION_NAME}' ya existe, reutilizando")

    # Crear vectorstore con LangChain + Qdrant
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    # Añadir documentos
    vectorstore.add_documents(chunks)
    print(f"  ✅ {len(chunks)} fragmentos guardados en Qdrant local\n")
    return vectorstore


# ─────────────────────────────────────────────────────────────────────────────
#  BLOQUE C: DSPy
# ─────────────────────────────────────────────────────────────────────────────
import dspy


def configurar_dspy():
    print("🧠 Configurando DSPy...")
    lm = dspy.LM(
        model=f"openai/{MODELO}",
        api_key=OPENROUTER_API_KEY,
        api_base=OPENROUTER_BASE_URL,
        max_tokens=600,
    )
    dspy.configure(lm=lm)
    print(f"  ✅ Modelo: {MODELO}\n")


class ExpertoOnePiece(dspy.Signature):
    """
    Eres un experto absoluto en One Piece de Eiichiro Oda.
    Tienes acceso a datos reales de la API oficial de One Piece.
    Responde con entusiasmo, detalle y precisión usando el contexto.
    Usa emojis cuando sea apropiado 🏴‍☠️⚔️🍎🌊.
    """
    contexto:  str = dspy.InputField(desc="Datos reales de la API de One Piece")
    pregunta:  str = dspy.InputField(desc="Pregunta del usuario")
    respuesta: str = dspy.OutputField(desc="Respuesta experta sobre One Piece")


class ModuloOnePiece(dspy.Module):
    def __init__(self):
        self.generar = dspy.ChainOfThought(ExpertoOnePiece)

    def forward(self, contexto: str, pregunta: str) -> str:
        return self.generar(contexto=contexto, pregunta=pregunta).respuesta


# ─────────────────────────────────────────────────────────────────────────────
#  BLOQUE D: Las 5 Tools
# ─────────────────────────────────────────────────────────────────────────────
from langchain.tools import Tool


def crear_tools(vectorstore: QdrantVectorStore, experto: ModuloOnePiece) -> List[Tool]:

    # ── Tool 1: Pregunta general (Qdrant RAG + DSPy) ──────────────────────────
    def preguntar_onepiece(pregunta: str) -> str:
        docs = vectorstore.similarity_search(pregunta, k=4)
        contexto = "\n\n".join([doc.page_content for doc in docs])
        return experto.forward(contexto=contexto, pregunta=pregunta)

    # ── Tool 2: Info de personaje ─────────────────────────────────────────────
    def info_personaje(nombre: str) -> str:
        personajes = obtener_personajes()
        encontrados = [p for p in personajes if nombre.lower() in p.get("name", "").lower()]

        if not encontrados:
            docs = vectorstore.similarity_search(nombre, k=3)
            contexto = "\n\n".join([doc.page_content for doc in docs])
            return experto.forward(contexto=contexto, pregunta=f"Cuéntame sobre el personaje {nombre}")

        resultado = ""
        for p in encontrados[:2]:
            resultado += f"👤 {p.get('name', '')}\n\n"
            if p.get('job'):         resultado += f"  🎯 Rol        : {p['job']}\n"
            if p.get('bounty'):      resultado += f"  💰 Bounty     : {p['bounty']}\n"
            if p.get('status'):      resultado += f"  ❤️  Estado     : {p['status']}\n"
            if p.get('origin'):      resultado += f"  🌍 Origen     : {p['origin']}\n"
            if p.get('crew'):        resultado += f"  🏴‍☠️ Tripulación: {p['crew']}\n"
            if p.get('devil_fruit'): resultado += f"  🍎 Fruta      : {p['devil_fruit']}\n"
            if p.get('age'):         resultado += f"  🎂 Edad       : {p['age']}\n"
            if p.get('height'):      resultado += f"  📏 Altura     : {p['height']}\n"
            resultado += "\n"
        return resultado

    # ── Tool 3: Info de fruta del diablo ──────────────────────────────────────
    def info_fruta(nombre: str) -> str:
        frutas = obtener_frutas()
        encontradas = [
            f for f in frutas
            if nombre.lower() in f.get("name", "").lower()
            or nombre.lower() in f.get("owner", "").lower()
        ]

        if not encontradas:
            docs = vectorstore.similarity_search(f"fruta {nombre}", k=3)
            contexto = "\n\n".join([doc.page_content for doc in docs])
            return experto.forward(contexto=contexto, pregunta=f"Cuéntame sobre la fruta {nombre}")

        resultado = ""
        for f in encontradas[:2]:
            resultado += f"🍎 {f.get('name', '')}\n\n"
            if f.get('type'):        resultado += f"  📂 Tipo    : {f['type']}\n"
            if f.get('owner'):       resultado += f"  👤 Usuario : {f['owner']}\n"
            if f.get('description'): resultado += f"  ⚡ Poder   : {f['description']}\n"
            resultado += "\n"
        return resultado

    # ── Tool 4: Info de saga ──────────────────────────────────────────────────
    def info_saga(nombre: str) -> str:
        sagas = obtener_sagas()
        encontradas = [s for s in sagas if nombre.lower() in s.get("title", "").lower()]

        if not encontradas:
            docs = vectorstore.similarity_search(f"saga {nombre}", k=3)
            contexto = "\n\n".join([doc.page_content for doc in docs])
            return experto.forward(contexto=contexto, pregunta=f"Explícame la saga {nombre}")

        resultado = ""
        for s in encontradas[:2]:
            resultado += f"📖 {s.get('title', '')}\n\n"
            if s.get('description'): resultado += f"  📝 {s['description']}\n"
            resultado += "\n"
        return resultado

    # ── Tool 5: Info de tripulación ───────────────────────────────────────────
    def info_tripulacion(nombre: str) -> str:
        crews = obtener_tripulaciones()
        encontradas = [
            c for c in crews
            if nombre.lower() in c.get("name", "").lower()
            or nombre.lower() in c.get("captain", "").lower()
        ]

        if not encontradas:
            docs = vectorstore.similarity_search(f"tripulación {nombre}", k=3)
            contexto = "\n\n".join([doc.page_content for doc in docs])
            return experto.forward(contexto=contexto, pregunta=f"Cuéntame sobre la tripulación {nombre}")

        resultado = ""
        for c in encontradas[:2]:
            resultado += f"🏴‍☠️ {c.get('name', '')}\n\n"
            if c.get('captain'):     resultado += f"  👑 Capitán : {c['captain']}\n"
            if c.get('description'): resultado += f"  📝 Info    : {c['description']}\n"
            if c.get('members'):     resultado += f"  👥 Miembros: {', '.join(c['members'][:5])}\n"
            resultado += "\n"
        return resultado

    return [
        Tool(
            name="preguntar_onepiece",
            func=preguntar_onepiece,
            description="Responde preguntas generales sobre One Piece usando Qdrant RAG + DSPy. Input: pregunta en lenguaje natural.",
        ),
        Tool(
            name="info_personaje",
            func=info_personaje,
            description="Busca datos reales de un personaje: bounty, fruta, tripulación, origen. Input: nombre del personaje. Ejemplo: 'Luffy', 'Zoro'.",
        ),
        Tool(
            name="info_fruta_diablo",
            func=info_fruta,
            description="Busca datos de una Fruta del Diablo: tipo, usuario y poderes. Input: nombre de la fruta o del usuario. Ejemplo: 'Mera Mera' o 'Ace'.",
        ),
        Tool(
            name="info_saga",
            func=info_saga,
            description="Busca información de una saga o arco. Input: nombre del arco. Ejemplo: 'Marineford', 'Wano', 'Alabasta'.",
        ),
        Tool(
            name="info_tripulacion",
            func=info_tripulacion,
            description="Busca datos de una tripulación de piratas. Input: nombre de la tripulación o capitán. Ejemplo: 'Straw Hat' o 'Luffy'.",
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  BLOQUE E: Agente ReAct
# ─────────────────────────────────────────────────────────────────────────────
from langchain.agents import create_react_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

PROMPT_REACT = PromptTemplate.from_template("""
Eres un agente experto en One Piece con datos reales de la API oficial. 🏴‍☠️
Usas Qdrant como base de datos vectorial para buscar información.

Herramientas:
{tools}

Formato de razonamiento:
Pensamiento: ¿qué necesito para responder?
Acción: nombre_herramienta
Entrada de acción: input para la herramienta
Observación: resultado
... (repite si hace falta)
Pensamiento: ya tengo la respuesta
Respuesta final: respuesta clara y entusiasta

Herramientas disponibles: {tool_names}

Pregunta: {input}
{agent_scratchpad}
""")


def crear_agente(tools: List[Tool]) -> AgentExecutor:
    print("🏴‍☠️ Creando agente experto en One Piece con Qdrant...")
    llm = ChatOpenAI(
        model=MODELO,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        temperature=0.3,
    )
    agente = create_react_agent(llm=llm, tools=tools, prompt=PROMPT_REACT)
    ejecutor = AgentExecutor(
        agent=agente,
        tools=tools,
        verbose=True,
        max_iterations=5,
        handle_parsing_errors=True,
    )
    print("  ✅ ¡Agente listo para zarpar!\n")
    return ejecutor


# ─────────────────────────────────────────────────────────────────────────────
#  BLOQUE F: Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 60)
    print("   🏴‍☠️  AGENTE IA EXPERTO EN ONE PIECE  🏴‍☠️")
    print("   RAG con Qdrant + API real de One Piece")
    print("=" * 60 + "\n")

    configurar_dspy()
    vectorstore = crear_base_vectorial()
    experto     = ModuloOnePiece()
    tools       = crear_tools(vectorstore, experto)
    agente      = crear_agente(tools)

    print("💡 Preguntas de ejemplo:\n")
    ejemplos = [
        "¿Cuál es el bounty de Luffy?",
        "Dame información del personaje Zoro",
        "¿Qué es la Mera Mera no Mi?",
        "Explícame la saga de Marineford",
        "¿Quiénes forman los Piratas del Sombrero de Paja?",
        "¿Qué tripulaciones existen en One Piece?",
    ]
    for i, p in enumerate(ejemplos, 1):
        print(f"  {i}. {p}")

    print("\n" + "-" * 60)
    print("Escribe tu pregunta o 'salir' para terminar")
    print("-" * 60 + "\n")

    while True:
        pregunta = input("Tú: ").strip()
        if not pregunta:
            continue
        if pregunta.lower() in ["salir", "exit", "quit"]:
            print("\n🏴‍☠️ ¡Que los vientos te sean favorables! ¡Bink's Sake!")
            break
        print()
        try:
            resultado = agente.invoke({"input": pregunta})
            print(f"\n✅ {resultado['output']}\n")
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()