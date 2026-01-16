#UI显示、只进行本地知识库问答

import streamlit as st
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import OllamaEmbeddings
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
import os

# ---------------------- 初始化配置 ----------------------
# 本地知识库路径（支持PDF/TXT）
KNOWLEDGE_BASE_PATH = "ThinkCentre_neo_Ultra.pdf"
# 向量数据库存储路径（自动生成，无需手动创建）
VECTOR_DB_PATH = "./chroma_local_db"
# 大模型配置（本地Ollama部署的模型）
#MODEL_NAME = "llama3:8b-q4_0"
MODEL_NAME = "qwen3:0.6b"
#电脑配置问题我选了"qwen3:0.6b"，但向量化数据库时发现它不支持embedding，只能在ollama列表下载专门embedding的千文模型
EMBED_MODEL_NAME = "qwen3-embedding:0.6b"
# ---------------------- 工具函数 ----------------------
@st.cache_resource(show_spinner="正在初始化知识库...")
def init_rag():
    # 1. 加载文档
    if KNOWLEDGE_BASE_PATH.endswith(".pdf"):
        loader = PyPDFLoader(KNOWLEDGE_BASE_PATH)
    elif KNOWLEDGE_BASE_PATH.endswith(".txt"):
        loader = TextLoader(KNOWLEDGE_BASE_PATH, encoding="utf-8")
    else:
        st.error("仅支持PDF/TXT格式文档！")
        return None
    documents = loader.load()

    # 2. 文档分块（避免语义断裂）
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,  # 每块500字
        chunk_overlap=50,  # 相邻块重叠50字（保持连贯性）
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    st.success(f"知识库加载成功！共分割为 {len(chunks)} 个内容块")

    # 3. 初始化向量数据库（存入本地）
    embeddings = OllamaEmbeddings(model=EMBED_MODEL_NAME)  # 用本地模型生成向量
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_PATH  # 向量数据存本地，下次无需重新加载
    )
    vector_db.persist()

    # 4. 初始化检索器（Top3相关内容）
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # 5. 初始化大模型（本地Ollama）
    llm = Ollama(model=MODEL_NAME, temperature=0.1)  # temperature越低越精准

    # 6. 串联检索+生成链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # 直接将检索内容传入模型生成
        retriever=retriever,
        return_source_documents=True  # 返回检索到的原始来源（方便验证）
    )
    return qa_chain

# ---------------------- Streamlit界面 ----------------------
def main():
    st.set_page_config(page_title="AI课程结课demo：本地RAG知识库问答", layout="wide", page_icon="🤖")
    st.title("🤖 AI课程结课demo：本地RAG知识库问答")
    st.caption("基于本地qwen3:0.6b模型+自定义知识库，实现隐私安全不联网;")

    # 初始化RAG链
    qa_chain = init_rag()
    if not qa_chain:
        return

    # 用户输入问题
    query = st.text_input("请输入你的问题：")
    if query:
        with st.spinner("正在检索并生成答案..."):
            # 执行问答
            result = qa_chain({"query": query})
            answer = result["result"]
            source_docs = result["source_documents"]

            # 显示答案
            st.subheader("回答：")
            st.write(answer)

            # 显示检索来源（方便验证）
            with st.expander("查看检索到的知识库来源", expanded=False):
                for i, doc in enumerate(source_docs, 1):
                    st.write(f"📄 来源{i}：")
                    st.write(f"文件路径：{doc.metadata['source']}")
                    st.write(f"内容片段：{doc.page_content[:200]}...")  # 显示前200字

if __name__ == "__main__":
    main()