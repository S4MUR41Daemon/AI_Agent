"""
=============================================================
  AGENTE IA EXPERTO EN ONE PIECE
  RAG + LangChain + DSPy + OpenRouter + Qdrant Local
  + API Real de One Piece
=============================================================
API usada    : https://api-onepiece.com (gratuita, sin key)
Vector store : Qdrant local (sin cuenta, sin servidor)
LLM          : Mistral 7B via OpenRouter (gratuito)
=============================================================
"""

import os
import requests
from typing import List
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# CONFIGURACION
# =============================================================================

OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODELO = "openai/gpt-4o-mini"

API_BASE            = "https://api.api-onepiece.com/v2"
QDRANT_PATH         = "./qdrant_onepiece"
COLLECTION_NAME     = "onepiece"


# =============================================================================
# BLOQUE A: CLIENTE DE LA API DE ONE PIECE
# =============================================================================

def llamar_api(endpoint: str):
    """Hace una peticion GET a la API de One Piece y devuelve los datos."""
    try:
        response = requests.get(f"{API_BASE}/{endpoint}", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        print(f"Error al llamar a la API: {e}")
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


# =============================================================================
# BLOQUE B: RAG CON QDRANT LOCAL
# Descarga datos de la API, los convierte en texto y los indexa en Qdrant
# =============================================================================

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


def construir_documentos_desde_api() -> list:
    """
    Descarga todos los datos de la API de One Piece y los convierte
    en cadenas de texto para indexarlas en Qdrant.
    """
    documentos = []

    print("Descargando personajes de la API...")
    for p in obtener_personajes()[:50]:
        texto = f"Personaje: {p.get('name', '')}\n"
        if p.get('job'):         texto += f"Rol: {p['job']}\n"
        if p.get('bounty'):      texto += f"Bounty: {p['bounty']}\n"
        if p.get('status'):      texto += f"Estado: {p['status']}\n"
        if p.get('origin'):      texto += f"Origen: {p['origin']}\n"
        if p.get('crew'):        texto += f"Tripulacion: {p['crew']}\n"
        if p.get('devil_fruit'): texto += f"Fruta del Diablo: {p['devil_fruit']}\n"
        if p.get('age'):         texto += f"Edad: {p['age']}\n"
        if p.get('height'):      texto += f"Altura: {p['height']}\n"
        documentos.append(texto)

    print("Descargando frutas del diablo de la API...")
    for f in obtener_frutas():
        texto = f"Fruta del Diablo: {f.get('name', '')}\n"
        if f.get('type'):        texto += f"Tipo: {f['type']}\n"
        if f.get('owner'):       texto += f"Usuario: {f['owner']}\n"
        if f.get('description'): texto += f"Poder: {f['description']}\n"
        documentos.append(texto)

    print("Descargando sagas de la API...")
    for s in obtener_sagas():
        texto = f"Saga: {s.get('title', '')}\n"
        if s.get('description'): texto += f"Descripcion: {s['description']}\n"
        documentos.append(texto)

    print("Descargando tripulaciones de la API...")
    for c in obtener_tripulaciones():
        texto = f"Tripulacion: {c.get('name', '')}\n"
        if c.get('captain'):     texto += f"Capitan: {c['captain']}\n"
        if c.get('description'): texto += f"Info: {c['description']}\n"
        documentos.append(texto)

    return documentos


DATOS_RESPALDO = [
    "Personaje: Monkey D. Luffy\nRol: Capitan\nBounty: 3.000.000.000\nFruta del Diablo: Gomu Gomu no Mi\nTripulacion: Piratas del Sombrero de Paja",
    "Personaje: Roronoa Zoro\nRol: Espadachin\nBounty: 1.111.000.000\nTripulacion: Piratas del Sombrero de Paja",
    "Fruta del Diablo: Mera Mera no Mi\nTipo: Logia\nUsuario: Portgas D. Ace\nPoder: Control del fuego",
    "Tripulacion: Piratas del Sombrero de Paja\nCapitan: Monkey D. Luffy",
    "Saga: Marineford\nDescripcion: Guerra entre piratas y marines para salvar a Ace.",
]


def crear_base_vectorial() -> QdrantVectorStore:
    """
    Crea la base de datos vectorial en Qdrant local.
    Los documentos vienen de la API de One Piece.
    """
    print("\nCargando datos desde la API de One Piece...")

    textos = construir_documentos_desde_api()

    if not textos:
        print("API no disponible. Usando datos de respaldo...")
        textos = DATOS_RESPALDO

    docs = [Document(page_content=t) for t in textos if t.strip()]

    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
    )

    print("Iniciando Qdrant local...")
    client = QdrantClient(path=QDRANT_PATH)

    try:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
        )
        print(f"Coleccion '{COLLECTION_NAME}' creada correctamente.")
    except Exception:
        print(f"Coleccion '{COLLECTION_NAME}' ya existe. Reutilizando.")

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    vectorstore.add_documents(chunks)
    print(f"{len(chunks)} fragmentos indexados en Qdrant.\n")

    return vectorstore


# =============================================================================
# BLOQUE C: MODULO DSPY
# Define como el LLM genera respuestas usando el contexto del RAG
# =============================================================================

import dspy


def configurar_dspy():
    """Configura DSPy para usar el modelo via OpenRouter."""
    print("Configurando DSPy...")
    lm = dspy.LM(
        model=f"openai/{MODELO}",
        api_key=OPENROUTER_API_KEY,
        api_base=OPENROUTER_BASE_URL,
        max_tokens=600,
    )
    dspy.configure(lm=lm)
    print(f"DSPy configurado con el modelo: {MODELO}\n")


class ExpertoOnePiece(dspy.Signature):
    """
    Eres un experto en One Piece, el manga y anime de Eiichiro Oda.
    Tienes acceso a datos reales de la API oficial de One Piece.
    Responde con precision y detalle usando el contexto proporcionado.
    Si el contexto no tiene la informacion, indícalo claramente.
    """
    contexto:  str = dspy.InputField(desc="Datos reales recuperados de la API de One Piece")
    pregunta:  str = dspy.InputField(desc="Pregunta del usuario sobre One Piece")
    respuesta: str = dspy.OutputField(desc="Respuesta detallada y precisa sobre One Piece")


class ModuloOnePiece(dspy.Module):
    """
    Modulo DSPy que usa ChainOfThought para razonar
    antes de generar la respuesta final.
    """
    def __init__(self):
        self.generar = dspy.ChainOfThought(ExpertoOnePiece)

    def forward(self, contexto: str, pregunta: str) -> str:
        resultado = self.generar(contexto=contexto, pregunta=pregunta)
        return resultado.respuesta


# =============================================================================
# BLOQUE D: TOOLS DEL AGENTE
# Cada tool tiene una funcion especifica que el agente puede usar
# =============================================================================

from langchain_core.tools import Tool


def crear_tools(vectorstore: QdrantVectorStore, experto: ModuloOnePiece) -> List[Tool]:

    # -- Tool 1: Pregunta general sobre One Piece (RAG + DSPy) ----------------
    def preguntar_onepiece(pregunta: str) -> str:
        docs = vectorstore.similarity_search(pregunta, k=4)
        contexto = "\n\n".join([doc.page_content for doc in docs])
        return experto(contexto=contexto, pregunta=pregunta)

    # -- Tool 2: Informacion de un personaje ----------------------------------
    def info_personaje(nombre: str) -> str:
        personajes = obtener_personajes()
        encontrados = [
            p for p in personajes
            if nombre.lower() in p.get("name", "").lower()
        ]

        if not encontrados:
            docs = vectorstore.similarity_search(nombre, k=3)
            contexto = "\n\n".join([doc.page_content for doc in docs])
            return experto(
                contexto=contexto,
                pregunta=f"Cuentame todo sobre el personaje {nombre} en One Piece"
            )

        resultado = ""
        for p in encontrados[:2]:
            resultado += f"Nombre     : {p.get('name', '')}\n"
            resultado += f"Rol        : {p.get('job', 'Desconocido')}\n"
            resultado += f"Bounty     : {p.get('bounty', 'Desconocido')}\n"
            resultado += f"Estado     : {p.get('status', 'Desconocido')}\n"
            resultado += f"Origen     : {p.get('origin', 'Desconocido')}\n"
            resultado += f"Tripulacion: {p.get('crew', 'Desconocida')}\n"
            resultado += f"Fruta      : {p.get('devil_fruit', 'Ninguna')}\n"
            resultado += f"Edad       : {p.get('age', 'Desconocida')}\n"
            resultado += f"Altura     : {p.get('height', 'Desconocida')}\n"
            resultado += "\n"
        return resultado

    # -- Tool 3: Informacion de una Fruta del Diablo --------------------------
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
            return experto(
                contexto=contexto,
                pregunta=f"Cuentame sobre la fruta del diablo {nombre}"
            )

        resultado = ""
        for f in encontradas[:2]:
            resultado += f"Fruta  : {f.get('name', '')}\n"
            resultado += f"Tipo   : {f.get('type', 'Desconocido')}\n"
            resultado += f"Usuario: {f.get('owner', 'Desconocido')}\n"
            resultado += f"Poder  : {f.get('description', 'Desconocido')}\n"
            resultado += "\n"
        return resultado

    # -- Tool 4: Informacion de una saga o arco argumental --------------------
    def info_saga(nombre: str) -> str:
        sagas = obtener_sagas()
        encontradas = [
            s for s in sagas
            if nombre.lower() in s.get("title", "").lower()
        ]

        if not encontradas:
            docs = vectorstore.similarity_search(f"saga {nombre}", k=3)
            contexto = "\n\n".join([doc.page_content for doc in docs])
            return experto(
                contexto=contexto,
                pregunta=f"Explicame la saga o arco {nombre} en One Piece"
            )

        resultado = ""
        for s in encontradas[:2]:
            resultado += f"Saga        : {s.get('title', '')}\n"
            resultado += f"Descripcion : {s.get('description', 'No disponible')}\n"
            resultado += "\n"
        return resultado

    # -- Tool 5: Informacion de una tripulacion -------------------------------
    def info_tripulacion(nombre: str) -> str:
        crews = obtener_tripulaciones()
        encontradas = [
            c for c in crews
            if nombre.lower() in c.get("name", "").lower()
            or nombre.lower() in c.get("captain", "").lower()
        ]

        if not encontradas:
            docs = vectorstore.similarity_search(f"tripulacion {nombre}", k=3)
            contexto = "\n\n".join([doc.page_content for doc in docs])
            return experto(
                contexto=contexto,
                pregunta=f"Cuentame sobre la tripulacion {nombre} en One Piece"
            )

        resultado = ""
        for c in encontradas[:2]:
            resultado += f"Tripulacion : {c.get('name', '')}\n"
            resultado += f"Capitan     : {c.get('captain', 'Desconocido')}\n"
            resultado += f"Info        : {c.get('description', 'No disponible')}\n"
            if c.get('members'):
                resultado += f"Miembros    : {', '.join(c['members'][:5])}\n"
            resultado += "\n"
        return resultado

    return [
        Tool(
            name="preguntar_onepiece",
            func=preguntar_onepiece,
            description=(
                "Responde preguntas generales sobre One Piece usando Qdrant RAG y DSPy. "
                "Input: pregunta en lenguaje natural."
            ),
        ),
        Tool(
            name="info_personaje",
            func=info_personaje,
            description=(
                "Devuelve datos reales de un personaje de One Piece: "
                "bounty, fruta del diablo, tripulacion, origen y mas. "
                "Input: nombre del personaje. Ejemplo: Luffy, Zoro, Nami."
            ),
        ),
        Tool(
            name="info_fruta_diablo",
            func=info_fruta,
            description=(
                "Devuelve datos de una Fruta del Diablo: tipo, usuario y poderes. "
                "Input: nombre de la fruta o del usuario. Ejemplo: Mera Mera no Mi, Ace."
            ),
        ),
        Tool(
            name="info_saga",
            func=info_saga,
            description=(
                "Devuelve informacion de una saga o arco argumental de One Piece. "
                "Input: nombre del arco. Ejemplo: Marineford, Wano, Alabasta, Enies Lobby."
            ),
        ),
        Tool(
            name="info_tripulacion",
            func=info_tripulacion,
            description=(
                "Devuelve datos de una tripulacion de piratas de One Piece. "
                "Input: nombre de la tripulacion o del capitan. Ejemplo: Straw Hat, Luffy."
            ),
        ),
    ]


# =============================================================================
# BLOQUE E: AGENTE REACT CON LANGCHAIN
# ReAct = Reason + Act: el agente razona y decide que tool usar
# =============================================================================

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

def crear_agente(tools: List[Tool]):
    """Crea el agente ReAct con LangGraph y OpenRouter."""
    print("Creando agente ReAct con LangGraph...")

    llm = ChatOpenAI(
        model=MODELO,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        temperature=0.2,
    )

    agente = create_react_agent(llm, tools)
    print("Agente creado correctamente.\n")
    return agente


# =============================================================================
# BLOQUE F: MAIN - PUNTO DE ENTRADA
# =============================================================================

def main():
    print("\n" + "=" * 60)
    print("   AGENTE IA EXPERTO EN ONE PIECE")
    print("   ARRRR PIRATA!!! SunnyAI, tu IA de confianza! :) \n")
    print("=" * 60 + "\n")

    # Montar todos los componentes
    configurar_dspy()
    vectorstore = crear_base_vectorial()
    experto     = ModuloOnePiece()
    tools       = crear_tools(vectorstore, experto)
    agente      = crear_agente(tools)

    # Preguntas de ejemplo
    print(". . . . . . \n")
    print("Preguntas de ejemplo que puedes hacer si te quedas sin ideas...:\n")
    ejemplos = [
        "Cual es el bounty de Luffy?",
        "Dame informacion del personaje Zoro",
        "Que es la Mera Mera no Mi?",
        "Explicame la saga de Marineford",
    ]
    for i, pregunta in enumerate(ejemplos, 1):
        print(f"  {i}. {pregunta}")

    print("\n" + "-" * 60)
    print("Escribe tu pregunta o 'salir' para terminar.")
    print("-" * 60 + "\n")

    # Bucle principal de conversacion
    while True:
        pregunta = input("Tu: ").strip()

        if not pregunta:
            continue

        if pregunta.lower() in ["salir", "exit", "quit"]:
            print("\nHasta luego.")
            break

        print()
        try:
            resultado = agente.invoke(
                {"messages": [HumanMessage(content=pregunta)]}
            )
            ultimo_mensaje = resultado["messages"][-1].content
            print(f"\nRespuesta: {ultimo_mensaje}\n")
        except Exception as e:
            print(f"\nError: {e}\n")

        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()