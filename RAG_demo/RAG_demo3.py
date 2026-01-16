# ---------------------- demo阶段终版 ----------------------streamlit run RAG_demo3.py
#①UI界面、②知识库可以加载word、excel、txt、pdf、③当第一次运行需要向量化知识库，后续不需要执行向量化知识库了、④当检索相似度低于阈值会直接调用大模型进行回复
import streamlit as st
from langchain.document_loaders import (
    PyPDFLoader, TextLoader, UnstructuredExcelLoader, Docx2txtLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import OllamaEmbeddings
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
# ✅ 核心新增：导入官方元数据清理函数
from langchain_community.vectorstores.utils import filter_complex_metadata
import os
import glob  # 批量读取文件夹下的所有文件
from sklearn.metrics.pairwise import cosine_similarity  # 新增：用于计算相关性分数

# ---------------------- 初始化配置 无改动 适配你的本地模型 ----------------------
# 本地知识库文件夹路径（放任意多PDF/TXT/Excel/Word文档）
KNOWLEDGE_BASE_FOLDER = "E:/001/RAG_demo/test"
# 自动创建知识库文件夹（无需手动创建）
if not os.path.exists(KNOWLEDGE_BASE_FOLDER):
    os.makedirs(KNOWLEDGE_BASE_FOLDER)

# 向量数据库存储路径
VECTOR_DB_PATH = "./chroma_local_db"
# 本地大模型配置（低配电脑适配）
MODEL_NAME = "qwen3:0.6b"
# 千问专用embedding模型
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


# ---------------------- 工具函数 批量加载【PDF+TXT+Excel+Word】+ 修复元数据报错 + 修复vector_db未赋值 ----------------------
@st.cache_resource(show_spinner="正在初始化知识库，批量加载所有文档中...")
def init_rag():
    # ✅ 修复点1：初始化embedding对象（公共使用，不用重复创建）
    embeddings = OllamaEmbeddings(model=EMBED_MODEL_NAME)
    vector_db = None  # ✅ 修复点2：提前给vector_db赋默认值，杜绝UnboundLocalError

    # 情况1：向量库路径不存在 → 全新加载文档+创建向量库
    if not os.path.exists(VECTOR_DB_PATH):
        all_documents = []  # 存放所有加载后的文档内容

        # 1. 读取文件夹内所有支持的文档：全格式集合
        pdf_files = glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.pdf"))
        txt_files = glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.txt"))
        excel_files = glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.xlsx")) + glob.glob(
            os.path.join(KNOWLEDGE_BASE_FOLDER, "*.xls"))
        word_files = glob.glob(os.path.join(KNOWLEDGE_BASE_FOLDER, "*.docx"))  # ✅ 修复点3：只读取docx，doc旧版不兼容Docx2txtLoader

        # 无文档时的友好提示
        if not pdf_files and not txt_files and not excel_files and not word_files:
            st.error(f"知识库文件夹【{KNOWLEDGE_BASE_FOLDER}】中未检测到任何支持的文档！支持格式：PDF/TXT/XLS/XLSX/DOCX")
            return None

        # 加载所有PDF文档
        for pdf_path in pdf_files:
            try:
                loader = PyPDFLoader(pdf_path)
                pdf_docs = loader.load()
                all_documents.extend(pdf_docs)
                st.info(f"✅ 已加载PDF：{os.path.basename(pdf_path)} | 共{len(pdf_docs)}页")
            except Exception as e:
                st.warning(f"⚠️ PDF加载失败 {os.path.basename(pdf_path)}：{str(e)[:50]}")

        # 加载所有TXT文档 - 中文utf-8编码防乱码
        for txt_path in txt_files:
            try:
                loader = TextLoader(txt_path, encoding="utf-8")
                txt_docs = loader.load()
                all_documents.extend(txt_docs)
                st.info(f"✅ 已加载TXT：{os.path.basename(txt_path)}")
            except Exception as e:
                st.warning(f"⚠️ TXT加载失败 {os.path.basename(txt_path)}：{str(e)[:50]}")

        # 加载所有Excel文档(xlsx/xls)
        for excel_path in excel_files:
            try:
                loader = UnstructuredExcelLoader(excel_path, mode="elements")
                excel_docs = loader.load()
                all_documents.extend(excel_docs)
                st.info(f"✅ 已加载Excel：{os.path.basename(excel_path)} | 共读取{len(excel_docs)}段内容")
            except Exception as e:
                st.warning(f"⚠️ Excel加载失败 {os.path.basename(excel_path)}：{str(e)[:50]}")

        # 加载所有Word文档 (.docx 新版 + .doc 旧版)
        for word_path in word_files:
            try:
                loader = Docx2txtLoader(word_path)
                word_docs = loader.load()
                all_documents.extend(word_docs)
                st.info(f"✅ 已加载Word：{os.path.basename(word_path)}")
            except Exception as e:
                st.warning(f"⚠️ Word加载失败 {os.path.basename(word_path)}：{str(e)[:50]}")

        # 文档加载完成汇总
        st.success(
            f"\n📚 全部文档加载完成！共加载 {len(pdf_files)}PDF + {len(txt_files)}TXT + {len(excel_files)}Excel + {len(word_files)}Word，合计文本片段 {len(all_documents)} 个")


        # 2. 文档分块（黄金配置 适配你的qwen3:0.6b 不要修改）
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,  # 每块500字，适配小模型上下文窗口
            chunk_overlap=50,  # 相邻块重叠50字，保证语义连贯不割裂
            length_function=len
        )
        chunks = text_splitter.split_documents(all_documents)
        st.success(f"📄 文档智能分块完成！共分割为 {len(chunks)} 个语义内容块")

        # ✅ 核心修复代码【关键一行，解决元数据报错】
        chunks = filter_complex_metadata(chunks)

        # 3. 初始化本地向量数据库
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=VECTOR_DB_PATH  # 向量数据本地持久化，下次无需重新加载
        )
        vector_db.persist()
        print(f"向量库创建完成并持久化到本地：{VECTOR_DB_PATH}")

    # ✅ 修复点4：核心关键 - 向量库路径存在时，加载已有的本地向量库并赋值给vector_db
    else:
        vector_db = Chroma(
            persist_directory=VECTOR_DB_PATH,
            embedding_function=embeddings
        )
        print(f"本地向量库已存在，直接加载：{VECTOR_DB_PATH}")

    # 4. 初始化检索器（检索Top3最相关内容）
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # 5. 初始化本地大模型
    llm = Ollama(model=MODEL_NAME, temperature=0.1)  # 低温度保证回答精准严谨

    # 6. 构建检索+生成问答链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True  # 返回检索来源，可溯源验证答案
    )

    embed_model = embeddings#复用嵌入模型(增加可读性，直接用embed_model也可以)
    return qa_chain, retriever, embed_model


# ---------------------- Streamlit前端界面 ----------------------
def main():
    st.set_page_config(page_title="AI课程结课demo：本地RAG知识库问答", layout="wide", page_icon="🤖")
    st.title("🤖 AI课程结课demo：本地RAG知识库问答")
    st.caption("基于本地qwen3:0.6b模型+全格式知识库【PDF+TXT+Excel+Word】，隐私安全不联网;")

    # 初始化RAG问答链
    qa_chain0 = init_rag()
    if not qa_chain0:
        return
    qa_chain, retriever, embed_model = qa_chain0  # 接收3个返回值

    # 用户提问输入框
    query = st.text_input("请输入你的问题：", placeholder="例如：ThinkCentre neo Ultra的配置参数？文档里的产品价格是多少？")
    if query:
        with st.spinner("正在检索知识库并生成精准答案..."):
        # 调用相关性判断函数is_retrieval_relevant获取是否相关、相关内容
            is_relevant, relevant_docs = is_retrieval_relevant(query, retriever, embed_model)
            if is_relevant:
                st.info("📄 已从知识库中检索到相关内容，基于知识库生成回答：")
                result = qa_chain({"query": query})
                answer = result["result"]
                source_docs = result["source_documents"]
                # 展示回答结果
                st.subheader("💡 回答：")
                st.write(answer)

                # 展示检索来源（精准溯源，含Word/Excel/PDF等文件路径）
                with st.expander("📖 查看检索到的知识库来源（点击展开）", expanded=False):
                    for i, doc in enumerate(source_docs, 1):
                        st.write(f"📄 来源{i}：")
                        st.write(f"📂 文件路径：{doc.metadata['source']}")
                        st.write(f"✏️ 内容片段：{doc.page_content[:300]}...")
                        st.divider()

            else:
                # 直接调用大模型，不传入知识库内容
                llm = Ollama(model=MODEL_NAME, temperature=0.1)
                # 构造提示词（明确让模型用自己的知识回答）
                prompt = f"请基于你的原生知识回答以下问题，无需参考外部知识库：{query}"
                answer = llm.invoke(prompt)  # 直接生成回答
                # 展示回答结果
                st.subheader("💡 回答：")
                st.write(answer)

if __name__ == "__main__":
    main()