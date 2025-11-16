#Chat Completion
import openai

client=openai.OpenAI(
  api_key="",
  base_url=""
)

response = client.chat.completions.create(
  model="GPT-4o",
  messages=[
    {"role":"system","content":sys_prompt},
    {"role":"user","content":user_prompt}
  ])
result=response.choices[0].message.content

# RAG
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

loader = CSVLoader(file_path="path",source_column="")
docs=loader.load()
text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
split_docs=text_splitter.split_documents(docs)
vectorstore=FAISS.from_documents(split_docs,embeddings)
vectorstore.save_local(persist_dir)

vectorstore_loaded = FAISS.load_local(persist_dir,embeddings)
similar_docs = vectorstore_loaded.similarity_search(query,k=top_n)

#Agent
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.tools import tool

model = ChatOpenAI(
    model="gpt-5",
    temperature=0.1,
    max_tokens=1000,
    timeout=30
    # ... (other params)
)

@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Results for: {query}"

@tool
def get_weather(location: str) -> str:
    """Get weather information for a location."""
    return f"Weather in {location}: Sunny, 72°F"

agent = create_agent(
    model=model,
    tools=[search, get_weather],
    system_prompt="You are a helpful assistant. Be concise and accurate."
)

  
