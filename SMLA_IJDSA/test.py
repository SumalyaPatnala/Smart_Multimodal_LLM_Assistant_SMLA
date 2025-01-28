import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from io import BytesIO
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.embeddings import OllamaEmbeddings

# Streamlit app
def main():
    st.title("Smart Multimodal LLM Assistant")

    # Upload PDF file
    pdf_file = st.file_uploader("Upload your PDF", type="pdf")
    if pdf_file is not None:
        # Load and split PDF into chunks
        file_content = BytesIO(pdf_file.read())
        pdf_loader = UnstructuredPDFLoader(file_path=None, file=file_content)
        documents = pdf_loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)

        st.write(f"Loaded {len(documents)} document(s).")

        # Initialize embeddings model
        # model = SentenceTransformer('all-MiniLM-L6-v2')
        # embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
        embeddings = OllamaEmbeddings(model='nomic-embed-text', show_progress=True)

        # Create a vector store (Chroma)
        vectordb = Chroma.from_documents(chunks, embeddings,collection_name="local-rag")
        retriever = vectordb.as_retriever()

        # Initialize ChatOllama LLM
        llm = ChatOllama(model='mistral')

        # Define the template for the query answering
        template = """
        You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
        If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
        {context}
        Question: {question}
        Helpful Answer:"""

        prompt = ChatPromptTemplate.from_template(template=template)

        # RAG Chain
        chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )

        # User input for question
        question = st.text_input("Enter a question related to the document")
        if question:
            answer = chain.invoke(question)
            st.write(f"Answer: {answer}")

    # For some pre-defined questions about social innovation (can be modified)
    predefined_questions = [
        "What are the key research questions addressed in the context of Social Innovation?",
        "What theoretical perspectives are discussed regarding Social Innovation?",
        "What hypotheses are made about the scalability of Social Innovation?",
        "What methodologies are employed to study the growth of Social Innovation?",
        "What are the main findings related to the scalability and impact of Social Innovation?"
    ]

    if st.button("Ask Predefined Questions"):
        for q in predefined_questions:
            st.write(f"**Question:** {q}")
            answer = chain.invoke(q)
            st.write(f"**Answer:** {answer}")
            st.write("-" * 100)


if __name__ == "__main__":
    main()
