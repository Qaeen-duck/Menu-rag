import logging
from fastapi import FastAPI, Request
from routes import query_route, system_route
from services.rag_service import rag_service
from contextlib import asynccontextmanager

# rag_service = AdvancedGraphRAGService()
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 初始化RAG系统")
    rag_service.initialize_system()
    print("query_router:", rag_service.query_router)
    rag_service.build_knowledge_base()
    print("✅ RAG系统初始化完成")
    yield


app = FastAPI(
            title="RAG System API",
            description="RAG后端服务系统",
            version="1.0",
            lifespan=lifespan
        )


app.include_router(query_route.router)
app.include_router(system_route.router)


@app.get(path="/", tags=["root"])
async def read_root():
    return {"message": "欢迎使用RAG System API", "version": "1.0"}