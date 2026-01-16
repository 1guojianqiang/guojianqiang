# rag_backend.py
from flask import Flask, request, jsonify
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import OllamaEmbeddings
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
import os
import json

app = Flask(__name__)

# 配置项
KNOWLEDGE_BASE_PATH = "ThinkCentre_neo_Ultra.pdf"
VECTOR_DB_PATH = "./chroma_local_db"
MODEL_NAME = "qwen3:0.6b"
EMBED_MODEL_NAME = "qwen3-embedding:0.6b"

# 全局变量：初始化一次RAG链，避免重复加载
qa_chain = None


def init_rag():
    """初始化RAG问答链（仅执行一次）"""
    try:
        # 1. 加载文档
        if KNOWLEDGE_BASE_PATH.endswith(".pdf"):
            loader = PyPDFLoader(KNOWLEDGE_BASE_PATH)
        elif KNOWLEDGE_BASE_PATH.endswith(".txt"):
            loader = TextLoader(KNOWLEDGE_BASE_PATH, encoding="utf-8")
        else:
            return None, "仅支持PDF/TXT格式文档！"

        documents = loader.load()

        # 2. 文档分块
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len
        )
        chunks = text_splitter.split_documents(documents)
        print(f"知识库加载成功！共分割为 {len(chunks)} 个内容块")

        # 3. 初始化向量数据库
        embeddings = OllamaEmbeddings(model=EMBED_MODEL_NAME)
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=VECTOR_DB_PATH
        )
        vector_db.persist()

        # 4. 初始化检索器
        retriever = vector_db.as_retriever(search_kwargs={"k": 3})

        # 5. 初始化大模型
        llm = Ollama(model=MODEL_NAME, temperature=0.1)

        # 6. 构建问答链
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
        return qa_chain, "RAG初始化成功"
    except Exception as e:
        return None, f"初始化失败：{str(e)}"


# 启动时初始化RAG
qa_chain, init_msg = init_rag()
print(f"初始化结果：{init_msg}")


@app.route("/api/qa", methods=["POST"])
def qa():
    """问答接口：接收问题，返回答案和来源"""
    if not qa_chain:
        return jsonify({"code": 500, "msg": "RAG未初始化成功", "data": None})

    # 获取前端传入的问题
    data = request.get_json()
    if not data or "query" not in data:
        return jsonify({"code": 400, "msg": "缺少问题参数", "data": None})

    query = data["query"]
    try:
        # 执行问答
        result = qa_chain({"query": query})
        answer = result["result"]
        source_docs = result["source_documents"]

        # 处理来源文档（序列化返回）
        sources = []
        for doc in source_docs:
            sources.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata,
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", 0)
            })

        return jsonify({
            "code": 200,
            "msg": "success",
            "data": {
                "answer": answer,
                "sources": sources
            }
        })
    except Exception as e:
        return jsonify({"code": 500, "msg": f"问答失败：{str(e)}", "data": None})


@app.route("/api/health", methods=["GET"])
def health():
    """健康检查接口"""
    return jsonify({"code": 200, "msg": "服务正常", "data": {"rag_init": bool(qa_chain)}})


if __name__ == "__main__":
    # 启动Flask服务，允许跨域（前端调试用）
    from flask_cors import CORS

    CORS(app)
    app.run(host="0.0.0.0", port=5000, debug=True)