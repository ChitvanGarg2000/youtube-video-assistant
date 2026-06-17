import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain  
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from dotenv import load_dotenv
from youtube_parser.parser import fetch_youtube_transcript, extract_video_id

load_dotenv()

VECTOR_STORE_DIR = "./vector_store"

def split_script(script: str) -> list:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return text_splitter.split_text(script)


def get_vector_store(chunks: list, collection_name: str) -> Chroma:
    embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2", api_key=os.getenv("GEMINI_API_KEY"))

    if os.path.isdir(VECTOR_STORE_DIR):
        try:
            vector_store = Chroma(
                collection_name=collection_name,
                embedding_function=embedding,
                persist_directory=VECTOR_STORE_DIR,
            )
            if vector_store._collection.count() > 0:
                return vector_store
        except Exception:
            pass

    vector_store = Chroma.from_texts(
        chunks,
        embedding=embedding,
        collection_name=collection_name,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=VECTOR_STORE_DIR,
    )
    return vector_store

def refine_retrieval_chain(retriever):
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", api_key=os.getenv("GEMINI_API_KEY"))
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful assistant that answers questions based on the provided context. "
            "If you don't know the answer, say you don't know.\n\n"
            "Context: {context}"),
            ("human", "{input}"),
        ]
    )
    stuff_documents_chain = create_stuff_documents_chain(llm=llm, prompt=prompt_template)
    return create_retrieval_chain(retriever, stuff_documents_chain)

url = input("Enter the YouTube video URL: ")
video_id = extract_video_id(url)
script = fetch_youtube_transcript(video_id)
chunks = split_script(script)
query = input("Enter your query: ")
vector_store = get_vector_store(chunks, collection_name=video_id)

retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 3, "lambda_mult": 0.7})
retrieval_chain = refine_retrieval_chain(retriever)

retrieval_result = retrieval_chain.invoke({"input": query})
