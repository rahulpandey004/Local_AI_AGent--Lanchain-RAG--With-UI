from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever
model=OllamaLLM(model="llama3.2")
template = """ You are an exeprt in answering questions about Brief Industrial Profile of District Kanpur Nagar Here are some relevant 
docs: {docs} 
Here is the question to answer: {question} """
prompt = ChatPromptTemplate.from_template(template)
while True:
    print("\n\n------------------------")
    question=input("Ask your Question ( Q/qto quit):")
    print("\n\n")
    if question=="Q" or question=="q":
        break

    DIP= retriever.invoke(question)
    chain=prompt | model
    result=chain.invoke({"docs":DIP,"question":question})
    print(result)