from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from .memory import get_vector_store, save_vector_store

# Wikipedia fetcher
wiki = WikipediaAPIWrapper()

# Research Agent
def research_agent(query):
    print(f"[Research Agent] Searching Wikipedia for: {query}")
    content = wiki.run(query)
    store = get_vector_store()
    store.add_texts([content])
    save_vector_store(store)
    return content

# Summarizer Agent
def summarizer_agent(query):
    print(f"[Summarizer Agent] Retrieving relevant information...")
    store = get_vector_store()
    retriever = store.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=False
    )
    answer = qa_chain.run(query)
    return answer
