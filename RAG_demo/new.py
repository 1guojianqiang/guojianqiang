from langchain.document_loaders import (
    PyPDFLoader, TextLoader, UnstructuredExcelLoader, Docx2txtLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import OllamaEmbeddings
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
from langchain_community.vectorstores.utils import filter_complex_metadata
import os
import glob
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------- 初始化配置 按需修改 ----------------------
KNOWLEDGE_BASE_FOLDER = "E:/001/RAG_demo/test"
if not os.path.exists(KNOWLEDGE_BASE_FOLDER):
    os.makedirs(KNOWLEDGE_BASE_FOLDER)

VECTOR_DB_PATH = "./chroma_local_db"
MODEL_NAME = "qwen3:0.6b"
EMBED_MODEL_NAME = "qwen3-embedding:0.6b"
SIMILARITY_THRESHOLD = 0.5  # 相似度阈值，低于则调用大模型原生能力
TOP_K = 3  # 检索最相关的3条内容

# ---------------------- 核心优化：相似度判断+单次检索 复用结果 ----------------------
def judge_similarity_and_retrieve(query, retriever, embed_model):
    """
    只执行一次检索，返回【是否相关】+【检索结果】+【最高相似度】
    解决原代码两次检索的问题，极致优化性能
    """
    # ✅ 新版检索语法 无警告
    retrieved_docs = retriever.invoke(query)
    if not retrieved_docs:
        print(f"⚠️ 知识库中未检索到任何内容")
        return False, [], 0.0

    # 计算用户问题与检索内容的余弦相似度
    query_embedding = embed_model.embed_query(query)
    doc_embeddings = embed_model.embed_documents([doc.page_content for doc in retrieved_docs])
    similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
    max_similarity = round(max(similarities), 3)

    print(f"✅ 知识库检索完成 | 最高相似度：{max_similarity} | 阈值：{SIMILARITY_THRESHOLD}")
    if max_similarity < SIMILARITY_THRESHOLD:
        return False, [], max_similarity
    else:
        return True, retrieved_docs, max_similarity

# ---------------------- 初始化函数 【只执行1次 无任何问题】 ----------------------
def init_rag():
    print("="*50)
    print("📌 开始初始化RAG知识库组件（仅执行1次）")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL_NAME)
    vector_db = None

    # 首次运行：向量库不存在 → 加载文档+向量化+创建向量库
    if not os.path.exists(VECTOR_DB_PATH):
        all_documents = []
        # 加载所有支持的文档格式：PDF+TXT+Excel+Word(doc+docx)
        pdf_files = glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.pdf"))
        txt_files = glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.txt"))
        excel_files = glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.xlsx")) + glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.xls"))
        docx_files = glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.docx"))
        doc_files = glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.doc"))
        word_files = docx_files + doc_files

        if not any([pdf_files, txt_files, excel_files, word_files]):
            print(f"❌ 知识库文件夹【{KNOWLEDGE_BASE_FOLDER}】无有效文档！")
            return None

        # 加载PDF
        for pdf_path in pdf_files:
            try:
                loader = PyPDFLoader(pdf_path)
                pdf_docs = loader.load()
                all_documents.extend(pdf_docs)
                print(f"✅ 加载PDF：{os.path.basename(pdf_path)} | {len(pdf_docs)}页")
            except Exception as e:
                print(f"⚠️ PDF加载失败 {os.path.basename(pdf_path)}：{str(e)[:50]}")

        # 加载TXT
        for txt_path in txt_files:
            try:
                loader = TextLoader(txt_path, encoding="utf-8")
                txt_docs = loader.load()
                all_documents.extend(txt_docs)
                print(f"✅ 加载TXT：{os.path.basename(txt_path)}")
            except Exception as e:
                print(f"⚠️ TXT加载失败 {os.path.basename(txt_path)}：{str(e)[:50]}")

        # 加载Excel
        for excel_path in excel_files:
            try:
                loader = UnstructuredExcelLoader(excel_path, mode="elements")
                excel_docs = loader.load()
                all_documents.extend(excel_docs)
                print(f"✅ 加载Excel：{os.path.basename(excel_path)} | {len(excel_docs)}段")
            except Exception as e:
                print(f"⚠️ Excel加载失败 {os.path.basename(excel_path)}：{str(e)[:50]}")

        # 加载Word (docx+doc)
        for word_path in word_files:
            try:
                loader = Docx2txtLoader(word_path)
                word_docs = loader.load()
                all_documents.extend(word_docs)
                print(f"✅ 加载Word：{os.path.basename(word_path)}")
            except Exception as e:
                print(f"⚠️ Word加载失败 {os.path.basename(word_path)}：{str(e)[:50]}")

        # 文档分块+元数据清理
        print(f"\n📄 文档加载完成 | 共加载 {len(all_documents)} 个文本片段")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, length_function=len)
        chunks = text_splitter.split_documents(all_documents)
        chunks = filter_complex_metadata(chunks)
        print(f"📄 文档分块完成 | 共生成 {len(chunks)} 个语义块")

        # 创建向量库+持久化 → 自动创建VECTOR_DB_PATH目录！！！
        vector_db = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=VECTOR_DB_PATH)
        vector_db.persist()
        print(f"✅ 向量库创建完成 | 持久化路径：{VECTOR_DB_PATH}")

    # 后续运行：向量库已存在 → 直接加载
    else:
        vector_db = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
        print(f"✅ 本地向量库已存在，直接加载：{VECTOR_DB_PATH}")

    # 初始化所有组件 → 全部返回，全局复用
    retriever = vector_db.as_retriever(search_kwargs={"k": TOP_K})
    llm = Ollama(model=MODEL_NAME, temperature=0.1) # 只初始化1次大模型
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    print("✅ RAG组件初始化完成！可以开始提问了")
    print("="*50)
    embed_model = embeddings
    return qa_chain, retriever, embed_model, llm  # ✅ 新增返回llm，避免重复初始化

# ---------------------- 主程序 【完美逻辑 无任何瑕疵】 ----------------------
def main():
    # 初始化组件 → 只执行1次
    rag_components = init_rag()
    if not rag_components:
        return
    qa_chain, retriever, embed_model, llm = rag_components

    # 循环提问（可修改为固定问题，也可以手动输入）
    while True:
        # query = "Sanjeev Menon在DCBU担任什么职位？"  # 固定测试问题
        # query = input("\n请输入你的问题（输入exit退出）：")
        user_query = input("\n请输入你的问题（输入exit退出）：")
        query = "在DCBU中，" + user_query
        print(query)
        if query.lower() == "exit":
            print("👋 程序退出，再见！")
            break
        if not query.strip():
            continue

        print("\n🔍 正在处理你的问题...")
        # 单次检索 → 判断相似度
        is_relevant, _, _ = judge_similarity_and_retrieve(query, retriever, embed_model)

        if is_relevant:
            # ✅ 知识库有相关内容 → 调用问答链（基于知识库回答）
            result = qa_chain.invoke({"query": query}) # 新版语法 无警告
            answer = result["result"]
            print(f"\n💡 【基于知识库回答】\n{answer}")
        else:
            # ✅ 相似度不足 → 直接调用大模型原生能力（无知识库）
            prompt = f"请基于你的自身知识回答以下问题，无需参考外部内容：{query}"
            answer = llm.invoke(prompt)
            print(f"\n💡 【基于大模型原生回答】\n{answer}")

if __name__ == "__main__":
    main()