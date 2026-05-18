from flask import Flask, render_template, request
from src.helper import data_embeddings
from langchain_groq import ChatGroq
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompts import *

import os
from store import vector_store

app = Flask(__name__)

load_dotenv()



embeddings = data_embeddings()


retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert Machine Learning assistant.
    Answer the user's question based ONLY on the provided context from the Machine Learning document.
    
    Rules:
    - Answer clearly and in simple English
    - If the answer is in the context, explain it with examples if possible
    - If the answer is NOT in the context, say "This topic is not covered in the provided Machine Learning document"
    - Break down complex ML concepts in easy to understand way
    - Do not make up answers outside the context
    
    Context: {context}"""),
    ("human", "{input}")
])


# Create chains
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)


@app.route("/")
def index():
    return render_template('chat.html')

@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    response = rag_chain.invoke({"input": msg})
    
    print("Response: ", response["answer"])
    return str(response["answer"])

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True)