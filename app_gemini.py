#Coditas Interview Prep
import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os

#pahile environment variables load karayche
load_dotenv()

#google generative ai chi api key set karaychi
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

#aata pahile pdf load karaychi

def load_pdf(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_content = PdfReader(pdf) #PdfReader class use karun uploaded pdf read karaychi
        for page in pdf_content.pages: #pdf madhil pratek page varun text extract karaycha
            text += page.extract_text() #text variable madhe sagla text concatenate karaycha
    return text

def get_text_chunks(text):
    #text splitter use karun text chunks madhe split karaycha
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
    chunks = text_splitter.split_text(text)
    return chunks

def create_vectorstore(text_chunks):
    #ata vector store banvaicha jyat embeddings store honar
    embeddings_from_chunks = GoogleGenerativeAIEmbeddings(model='models/embedding-001') #embedding model specify karaycha, free wala ghetla ahe
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings_from_chunks) #FAISS vector store madhe text chunks ani embeddings add karayche
    vector_store.save_local("faiss_index") #vector store local disk var save karaycha
    return vector_store

def get_qa_chain():
    prompt_template = """You are a helpful AI assistant that helps people find information. Answer everything from the pdf, 
    if you don't know the answer, just say that you don't know, don't try to make up an answer. \n
    Question: {question} \n
    Context: {context} \n\n\n
    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-image", temperature=0.3,transport="rest") #Gemini Pro model use karaycha and temperature set karaycha
    prompt = PromptTemplate(template=prompt_template, input_variables=["question", "context"])
    chain = load_qa_chain(model,chain_type="stuff", prompt=prompt) #QA chain load karaycha with specified model and prompt
    return chain

def answer_question(question):
    embeddings = GoogleGenerativeAIEmbeddings(model='models/embedding-001') #embedding model specify karaycha
    new_db = FAISS.load_local("faiss_index", embeddings,allow_dangerous_deserialization=True) #local disk varun vector store load karaycha
    docs = new_db.similarity_search(question, k=3) #similarity search karaychi with top 3 relevant documents
    qa_chain = get_qa_chain() #QA chain get karaychi
    response = qa_chain({"input_documents" : docs, "question": question},return_only_outputs=True) #QA chain run karaycha with retrieved documents and user question
    print(response)
    st.write("Reply:",response['output_text']) #response streamlit app madhe display karaycha

def main():
    st.set_page_config(page_title = "Gemini PDF Chatbot : Upload your documents and have them explained by Gemini")
    st.header("Gemini PDF Chatbot :books:")
    user_question = st.text_input("Ask your question about your documents here:")

    if user_question:
        answer_question(user_question)
    else:
        st.write("Please ask a valid question to get an answer.")
    pdf_docs = st.file_uploader("Upload your PDF documents here and click on 'Process'", accept_multiple_files=True)
    if st.button("Process"):
        with st.spinner("Processing"):
            raw_text = load_pdf(pdf_docs) #uploaded pdfs load karayche
            text_chunks = get_text_chunks(raw_text) #text chunks madhe split karaycha
            create_vectorstore(text_chunks) #vector store create karaycha
        st.success("Processing complete. You can now ask questions about your documents.")

if __name__ == '__main__':
    main()