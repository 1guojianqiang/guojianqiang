#①UI界面、②知识库只能加载单个pdf、③当检索相似度低于阈值会直接调用大模型进行回复

import streamlit as st
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import OllamaEmbeddings
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
import os
from sklearn.metrics.pairwise import cosine_similarity  # 新增：用于计算相关性分数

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
SIMILARITY_THRESHOLD = 0.5  # 相关性阈值：低于0.5认为知识库无相关内容

# ---------------------- 相关性判断 ----------------------
# 判断检索结果是否与问题相关，（query: 用户问题）（retriever: 检索器）（embed_model: 嵌入模型）（return: (是否相关, 检索到的内容)）
def is_retrieval_relevant(query, retriever, embed_model):

    # 1. 执行检索
    retrieved_docs = retriever.get_relevant_documents(query)
    if not retrieved_docs:  # 无任何检索结果，直接判定为无关
        return False, []

    # 2. 计算用户问题与检索内容的相似度（判断相关性）
    query_embedding = embed_model.embed_query(query)  # 问题向量
    doc_embeddings = embed_model.embed_documents([doc.page_content for doc in retrieved_docs])  # 检索内容向量

    # 3. 计算余弦相似度（0-1之间，越接近1越相关）
    similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
    max_similarity = max(similarities)  # 取最高相似度分数

    # 4. 若最高分数低于阈值，判定为无关；否则保留相关内容
    if max_similarity < SIMILARITY_THRESHOLD:
        return False, []
    else:
        return True, retrieved_docs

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
    embed_model = OllamaEmbeddings(model=EMBED_MODEL_NAME)  # 用本地模型生成向量
    embeddings = embed_model  # 复用嵌入模型(增加可读性，直接用embed_model也可以)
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
    #返回3个对象：qa链、检索器、嵌入模型
    return qa_chain, retriever, embed_model


# ---------------------- Streamlit界面 ----------------------
def main():
    st.set_page_config(page_title="AI课程结课demo：本地RAG知识库问答", layout="wide", page_icon="🤖")
    st.title("🤖 AI课程结课demo：本地RAG知识库问答")
    st.caption("基于本地qwen3:0.6b模型+自定义知识库，无相关内容时直接使用模型原生知识;对问答执行逻辑增加了分支判断")

    # 初始化init_rag（）：RAG链、检索器与嵌入模型
    init_result = init_rag()
    if not init_result:
        return
    qa_chain, retriever, embed_model = init_result  # 接收3个返回值

    # 用户输入问题
    query = st.text_input("请输入你的问题：")
    if query:
        with st.spinner("正在检索并生成答案..."):
            # 调用相关性判断函数is_retrieval_relevant获取是否相关、相关内容
            is_relevant, relevant_docs = is_retrieval_relevant(query, retriever, embed_model)
            if is_relevant:
            # 如果相关执行本地知识库qa_chain问答
                st.info("📄 已从知识库中检索到相关内容，基于知识库生成回答：")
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
            else:
                #否则就是与本地知识库无关，调用原生数据库进行回复
                st.info("🔍 知识库中未找到相关内容，使用本地模型原生知识回答：")
                # 直接调用大模型，不传入知识库内容
                llm = Ollama(model=MODEL_NAME, temperature=0.1)
                # 构造提示词（明确让模型用自己的知识回答）
                prompt = f"请基于你的原生知识回答以下问题，无需参考外部知识库：{query}"
                answer = llm.invoke(prompt)  # 直接生成回答

                # 显示答案（无知识库来源）
                st.subheader("回答：")
                st.write(answer)

if __name__ == "__main__":
    main()