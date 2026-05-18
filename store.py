import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from src.helper import *


load_dotenv()

docs = load_documents("Data/")
chunking_data = chunking_data(docs)
embeddings = data_embeddings()

vector_store = FAISS.from_documents(documents=chunking_data, embedding=embeddings)
